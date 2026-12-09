# llm-gateway

A small, self-hosted multi-provider LLM gateway: a fallback chain across
Anthropic / Claude on Google Vertex AI / Gemini on Vertex AI / Azure AI Foundry (incl. Llama) / Groq / OpenAI / Hugging Face (and Mistral, OpenRouter, any OpenAI-compatible host), a circuit breaker (per provider, per model for model-specific failures), PII-masked OTel
tracing, and an OpenAI-compatible HTTP API — so any app can point at one
provider and quietly keep working when that provider is down, rate-limited,
or missing a key.

Extracted from the LLM-router hardening work in the
[InterviewAI](https://github.com/AdamczykMaciej/interviewer) backend, and
generalized to have zero product-specific coupling.

## Quick start (five minutes, no API key)

```bash
pip install "llm-gateway @ git+https://github.com/AdamczykMaciej/llm-gateway.git"
```

The snippet below runs as written: a fake provider stands in for the network, so
you see the whole path (config, routing, usage, cost) before you add a real key.
For a real call, drop the `with patch(...)` line and pass your key.

<!-- runnable: quickstart -->
```python
from unittest.mock import AsyncMock, patch

from llm_gateway import GatewayConfig, complete_with_usage
from llm_gateway.providers.base import ProviderResult

fake = ProviderResult(text="Hello!", model="fake-model", input_tokens=12, output_tokens=3)
config = GatewayConfig(anthropic_api_key="sk-ant-fake", provider_order="anthropic")

with patch("llm_gateway.router.CALLS", {"anthropic": AsyncMock(return_value=fake)}):
    result = await complete_with_usage(system="Be brief.", prompt="Hi!", config=config)

assert result.text == "Hello!" and result.provider == "anthropic"
print(result.text, result.usage.input_tokens, result.usage.output_tokens)
```

Every snippet below is executed by `tests/test_readme_snippets.py` against fake
providers (no network), so they cannot drift from the code. They assume
`await` at the top level (a notebook, `python -m asyncio`, or inside your own
`async def`) and a `config` built from your real keys, shown as fake ones here.

## Feature guide (0.18)

### Failover and policy

Providers are tried in `provider_order`; a failure moves to the next one. A
`ProviderPolicy` narrows the chain per call (residency, `only`/`ignore`, cost cap).

<!-- runnable: failover -->
```python
from llm_gateway import GatewayConfig, ProviderPolicy, complete_with_usage

config = GatewayConfig(
    anthropic_api_key="sk-ant-fake", groq_api_key="gsk-fake", provider_order="anthropic,groq"
)

# anthropic is down: groq answers. result.provider says who served the call.
result = await complete_with_usage(system="Be brief.", prompt="Hi!", config=config)
assert result.provider == "groq"

# Skip a provider for one call without touching the config.
policy = ProviderPolicy(ignore=("anthropic",))
result = await complete_with_usage(system="Be brief.", prompt="Hi!", config=config, policy=policy)
assert result.provider == "groq"
```

### Streaming and the restart marker

With `restart_on_failure=True`, a provider that dies after it already yielded
text hands over to the next one. The new attempt begins with a marker delta
(`delta.restart is True`): discard everything received before it.

<!-- runnable: stream_restart -->
```python
from llm_gateway import GatewayConfig, stream_chat

config = GatewayConfig(
    anthropic_api_key="sk-ant-fake", groq_api_key="gsk-fake", provider_order="anthropic,groq"
)
parts: list[str] = []
async for delta in stream_chat(
    messages=[{"role": "user", "content": "Say hello."}], config=config, restart_on_failure=True
):
    if delta.restart:
        parts.clear()  # also reset tool-call aggregation and any text already shown
        continue
    if delta.content:
        parts.append(delta.content)

assert "".join(parts) == "Hello there"  # no "Hel" left over from the failed attempt
```

### Validating returned tool calls: `validate_tool_calls` (0.34.0)

`chat(validate_tool_calls=...)` checks every reply's tool calls with `check_tool_calls`
inside the provider attempt: unknown (hallucinated) tool, arguments failing the tool's
schema (types, required, enum, `additionalProperties: false`, string/array length
bounds) and arguments larger than `stream_max_tool_arguments_chars`. `"off"` (default)
changes nothing, `"warn"` logs names and paths (never values) and returns the reply,
`"error"` raises `ToolCallInvalidError`, so the engine fails over to the next provider.
Off by default because a stricter schema than the model was trained on would turn
today's working replies into failures; try `"warn"` first. Malformed JSON arguments
(truncated, trailing text, single quotes, duplicate keys, NaN) were already
`InvalidOutputError` on every OpenAI-style host; Anthropic and Vertex return parsed
objects.

`stream_chat(validate_tool_calls=...)` (0.35.0) applies the same checks when the streamed
fragments are complete (at the end of the provider's stream), plus a check that each call's
arguments are a JSON object. `"warn"` streams unchanged and logs. `"error"` holds back tool-call
fragments until the check passes; text before them streams at once. If the check fails and
nothing was yielded yet, the engine fails over to the next provider; if text was already
yielded, `ToolCallInvalidError` is raised to the consumer without failover (a restart marker
also counts as yielded).

### Tool calling and the `check_tool_calls` feedback loop

`check_tool_calls` validates a model's tool calls (known tool, arguments match the
schema) and never raises. Answer each issue with `tool_error_message` and call
again: the model usually corrects itself.

<!-- runnable: tool_loop -->
```python
import json

from llm_gateway import GatewayConfig, chat, check_tool_calls, tool_error_message

config = GatewayConfig(anthropic_api_key="sk-ant-fake", provider_order="anthropic")
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }
]
messages = [{"role": "user", "content": "Weather in Warsaw?"}]

for _ in range(3):  # bound the loop
    reply = await chat(messages=messages, tools=tools, config=config)
    if not reply.tool_calls:
        break
    messages.append(
        {
            "role": "assistant",
            "content": reply.content,
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in reply.tool_calls
            ],
        }
    )
    issues = {i.call_id: i for i in check_tool_calls(tools, reply.tool_calls)}
    for call in reply.tool_calls:
        if call.id in issues:
            messages.append(tool_error_message(issues[call.id]))  # model gets to retry
        else:
            messages.append({"role": "tool", "tool_call_id": call.id, "content": "18C, clear"})

assert reply.content == "It is 18C and clear in Warsaw."
```

### Structured output

<!-- runnable: structured -->
```python
from pydantic import BaseModel, Field

from llm_gateway import GatewayConfig, complete_with_usage


class Verdict(BaseModel):
    score: int = Field(ge=0, le=100)
    summary: str


config = GatewayConfig(anthropic_api_key="sk-ant-fake", provider_order="anthropic")
result = await complete_with_usage(
    system="Score the answer.", prompt="...", config=config, output_schema=Verdict
)
assert isinstance(result.parsed, Verdict) and result.parsed.score == 90
```

A reply that is not valid JSON, or fails the schema, fails over to the next
provider (see `validate=` and `repair_attempts=` below).

### Metering with `on_attempt`

One `AttemptReport` per provider attempt, failed ones included (they may have been
billed). No prompt or reply text is in it.

<!-- runnable: on_attempt -->
```python
from llm_gateway import AttemptReport, GatewayConfig, complete

ledger: list[tuple[str, str, str, float | None]] = []


async def meter(r: AttemptReport) -> None:
    ledger.append((r.provider, r.model, r.outcome, r.cost_usd))


config = GatewayConfig(
    anthropic_api_key="sk-ant-fake",
    groq_api_key="gsk-fake",
    provider_order="anthropic,groq",
    on_attempt=meter,
)
await complete(system="Be brief.", prompt="Hi!", config=config)
assert [row[2] for row in ledger] == ["failed", "succeeded"]
```

### Budgets

`ProviderPolicy(max_cost_usd=...)` skips providers whose estimated worst case is over
the cap; `budget_check` is your own gate (sync or async), called before each attempt
with `(provider, model, estimated_cost_usd)`. A denial never trips the breaker. If
every provider is denied, `PolicyViolationError` is raised.

<!-- runnable: budgets -->
```python
from llm_gateway import GatewayConfig, PolicyViolationError, ProviderPolicy, complete_with_usage

config = GatewayConfig(
    anthropic_api_key="sk-ant-fake", groq_api_key="gsk-fake", provider_order="anthropic,groq"
)
seen: list[str] = []


def allow_only_groq(provider: str, model: str, estimated_cost_usd: float | None) -> bool:
    seen.append(provider)
    return provider == "groq"


result = await complete_with_usage(
    system="Be brief.",
    prompt="Hi!",
    config=config,
    policy=ProviderPolicy(budget_check=allow_only_groq),
)
assert result.provider == "groq" and seen[0] == "anthropic"

try:
    await complete_with_usage(
        system="Be brief.",
        prompt="Hi!",
        config=config,
        policy=ProviderPolicy(budget_check=lambda p, m, c: False),
    )
except PolicyViolationError:
    pass  # nothing was sent anywhere
else:
    raise AssertionError("expected PolicyViolationError")
```

### Timeouts: first token, idle, deadline

| Setting (env) | Default | Bounds | On expiry |
|---|---|---|---|
| `first_token_timeout_seconds` (`FIRST_TOKEN_TIMEOUT_SECONDS`) | unset | `stream_chat()` only: time to the first chunk | `FirstTokenTimeoutError`; fails over, nothing was yielded yet |
| `stream_idle_timeout_seconds` (`STREAM_IDLE_TIMEOUT_SECONDS`) | 30 | streaming: the wait for the response to start and each gap between chunks | provider timeout; fails over (restart marker if opted in and text was already yielded) |
| `request_timeout_seconds` (`REQUEST_TIMEOUT_SECONDS`) | 45 | one non-streaming attempt | provider timeout; fails over |
| `call_deadline_seconds` (`CALL_DEADLINE_SECONDS`) | 90 | the whole call: every attempt, retry, backoff and failover | `LLMDeadlineExceeded`; no more failover |

Before the first chunk the smallest of first-token, idle and the remaining deadline
applies; after it, only idle and the deadline.

A single call can set its own total budget with `deadline_seconds=` on `complete()`,
`complete_with_usage()`, `chat()` and `stream_chat()`; it replaces `call_deadline_seconds`
for that call (`None`, the default, keeps the config value; a non-positive or non-finite
value raises `InvalidRequestError`). The remaining time caps each attempt's timeout, a
backoff or `Retry-After` wait that does not fit is skipped, no fallback starts once the
budget is spent, and `repair_attempts` calls draw from the same budget. Running out raises
`LLMDeadlineExceeded` (an `LLMError`), which is not counted against any provider's circuit
breaker:

```python
from llm_gateway import complete

await complete(system="...", prompt="...", deadline_seconds=8)
```

<!-- runnable: timeouts -->
```python
from llm_gateway import GatewayConfig, stream_chat

config = GatewayConfig(
    anthropic_api_key="sk-ant-fake",
    groq_api_key="gsk-fake",
    provider_order="anthropic,groq",
    first_token_timeout_seconds=0.05,  # give up on a silent provider quickly
    stream_idle_timeout_seconds=30,
    call_deadline_seconds=60,
)
text = "".join(
    [
        d.content
        async for d in stream_chat(
            messages=[{"role": "user", "content": "Say hello."}], config=config
        )
        if d.content
    ]
)
assert text == "Hello there"  # the silent first provider was skipped
```

### Pricing

Prices are USD per million tokens, keyed `provider/model`, including long-context
tiers and cache rates. Print the built-in table (no network):

```bash
python -m llm_gateway.pricing --list
```

<!-- runnable: pricing -->
```python
from llm_gateway import ModelPrice, Usage
from llm_gateway.pricing import cost_usd, lookup_price

price = lookup_price("anthropic", "claude-haiku-5-5")
assert price is not None
print(cost_usd(price, Usage(input_tokens=1_000, output_tokens=500)))

# Your own price (or a model with none): override per call or via MODEL_PRICES.
mine = ModelPrice(input_per_mtok=1.0, output_per_mtok=2.0)
assert cost_usd(mine, Usage(input_tokens=1_000_000, output_tokens=1_000_000)) == 3.0
assert cost_usd(None, Usage(input_tokens=1, output_tokens=1)) is None  # unknown, never 0
```

#### Reserving budget before a call (0.28.0)

Do not take the maximum over the whole price table: a price row for a model your
config never calls (a new premium model, say) would inflate every estimate. Price
only what the call can route to:

<!-- runnable: estimate-max-cost -->
```python
from llm_gateway import GatewayConfig, ModelPrice, estimate_max_cost

config = GatewayConfig(
    anthropic_api_key="k",
    claude_model="m1",
    provider_order="anthropic",
    model_prices={"anthropic/m1": ModelPrice(input_per_mtok=1.0, output_per_mtok=2.0)},
)
est = estimate_max_cost(config, input_tokens=10_000, max_output_tokens=1_000)
if est.max_cost_usd is None:  # unpriced model, or nothing routable: never treated as 0
    raise RuntimeError(f"cannot price: {est.unpriced or dict(est.excluded)}")
reserve = est.max_cost_usd  # reserve this, then settle with Completion.cost_usd
assert est.models[0].key == "anthropic/m1"
```

`estimate_max_cost(config, input_tokens=, max_output_tokens=, policy=None,
provider=None, model=None, chat=False)` runs the router's own planner, so it covers
the `provider_order` chain minus providers without credentials, retired models and
anything `config.policy` or the per-call `policy` excludes. Pass the same `policy`,
`provider`/`model` and `chat` flag as the real call. `routable_models(config, ...)`
lists the pairs. A `CostEstimate` has `models`, `max_cost_usd` (`None` if any
routable model is unpriced or nothing is routable), `unpriced`, `excluded`,
`complete` and `priced_max_cost_usd` (a lower bound). Since 0.30.0 the anthropic
`claude_model_fallback` (the one-shot retry model) is listed after the primary, so the
reserve covers it; an unpriced fallback makes `max_cost_usd` `None`. Set `MODEL_PRICES` for any
model you route to that the built-in table lacks.

### Action policy: what may an agent do (opt-in)

`ActionPolicy` authorises *tool calls*; it is unrelated to `ProviderPolicy`, which routes providers.
Nothing is wired into `complete()`: ask an `ActionGuard` before running each tool.

Which to use: `gate_tool_calls()` is the simple option (named sensitive tools run only if a
callback returns exactly `True`). Reach for `ActionGuard` when you need rules per tool, a
tamper-evident decision log or an evidence report. A set of read-only, owner-scoped tools needs
neither.

```python
from llm_gateway import ActionGuard, ActionLog, ActionPolicy, ActionRequest, DeclarativeEngine

policy = ActionPolicy.load(
    {
        "id": "coach",
        "version": "1",
        "rules": [
            {"tool": "read_cv", "effect": "allow"},
            {
                "tool": "send_email",
                "effect": "require_approval",
            },  # effects: allow, require_approval, block, halt
        ],
    }
)


class AskHuman:  # an ApprovalHandler; only a literal True approves
    async def request_approval(self, request, summary, expires_at):
        return False  # ask a person here (human-gate or your own UI)


guard = ActionGuard(DeclarativeEngine(policy), log=ActionLog(), approval=AskHuman())
decision = await guard.authorize(ActionRequest("user-1", "coach", "read_cv", {"id": 3}))
if decision.outcome == "allow":
    ...  # "halt" means stop the whole agent run
```

- `Rule` is one entry of `ActionPolicy.rules`; `Decision` is what `authorize()` returns (outcome,
  reason, policy id and version); `Verification` is what the log's `verify()` returns.
- Default deny: an unknown tool or missing rule is `block`. Fail closed: an engine error, malformed
  answer, handler error, denial or expiry is `block` (`approval_expired`); only `True` approves.
- `ApprovalHandler` is a protocol (`request_approval(request, summary, expires_at) -> bool`); the
  summary is built by code from argument names, never from model text. `human-gate` can implement it
  but is not a dependency. `ActionPolicy.missing_rules(tools)` helps a test keep rules in step.
- `ActionLog` is append-only and hash-chained: argument digest plus a PII-masked preview (`mask_pii`,
  best effort, 120 chars), never raw arguments. `verify()` / `verify_records()` report the first
  bad record (pass `expected_head` to catch truncation), `to_jsonl()` exports, decisions are also
  OpenTelemetry span events, and `evidence_report()` counts decisions per policy version.
- Engine-neutral: `PolicyEngine.evaluate(request) -> response` uses the OpenID AuthZEN Authorization
  API 1.0 Access Evaluation shapes (checked against the final spec, 2026-11-17): request
  `{subject:{type,id,properties}, action:{name,properties}, resource:{type,id,properties}, context}`,
  response `{decision: bool, context}`. Here the subject is the agent (the principal and delegation
  chain are in `properties`), the action is `invoke`, the resource is the tool; a response context may
  add `outcome` (`require_approval` or `halt`) and `reason_code`. No Cedar, Cerbos or OPA bindings
  are shipped. An adapter needs only: a class with `policy_id`, `policy_version` and `evaluate()`
  that maps these mappings to the engine (for Cedar: principal/action/resource entities plus context)
  and maps its allow/deny and any obligation back to `{decision, context}`.

### Security notes

- **Redirects are off** on every provider client: a redirect cannot carry your key to another host.
- **Base URLs are guarded**: `openai_compat_base_url`, `huggingface_base_url` and the
  Azure endpoint must be http(s) with a host and no `user:password@`; cloud-metadata
  hosts are rejected. The validation message never repeats the URL. Since 0.31.0 they must also
  be `https://` and not localhost or a private/loopback IP; set `allow_insecure_base_urls=True`
  (`ALLOW_INSECURE_BASE_URLS=true`) for a local model server. Vertex model ids are checked
  before they go into the URL path.
- **Response size caps (0.32.0)**: a guard on every SDK client (openai, azure, groq, openai_compat,
  huggingface, mistral, openrouter, gemini, anthropic, vertex) bounds what a hostile or broken
  endpoint can make the gateway read. Counted in decoded bytes, so a compression bomb is stopped
  too; the connection is closed at once and `ResponseTooLargeError` is raised (a
  `StreamTooLargeError`/`InvalidOutputError`: fails over, not retried, not counted by the circuit
  breaker). `0` disables a cap.

  | Setting (env) | Default | Bounds |
  |---|---|---|
  | `max_response_body_bytes` (`MAX_RESPONSE_BODY_BYTES`) | 32 MiB | one non-streamed body, error bodies included |
  | `max_sse_event_bytes` (`MAX_SSE_EVENT_BYTES`) | 8 MiB | one SSE event (so also any line) |
  | `max_stream_bytes` (`MAX_STREAM_BYTES`) | 128 MiB | a whole SSE stream, framing included |

  Sizing: output is capped by `max_tokens` (at most ~128k tokens, i.e. ~0.5 MB of text, ~1.5 MB
  with every character JSON-escaped; a one-token stream chunk is ~300 bytes, so ~40 MB per
  stream), leaving 5x or more headroom, so normal replies never hit a cap. The text-level
  `stream_max_total_chars` / `stream_max_tool_arguments_chars` caps still apply on top.
  Gaps: a Content-Length over the body cap is refused before any read, but a decoder can expand
  one wire chunk (<= ~64 KiB, ~1000x for gzip) before the check, so memory can briefly exceed a
  cap by that much; the Google/Entra credential fetches (`google-auth`, `azure-identity`) use
  their own HTTP stacks and are not covered; with `sdk_max_retries > 0` the SDK may re-request
  after an oversized reply.
- **Redaction**: provider error text is scrubbed (`redact_secrets`) and bounded before it
  reaches an exception, a span or an HTTP response. `AttemptReport` carries an error
  *class name* only. Spans and logs never hold prompts or replies.

<!-- runnable: security -->
```python
from pydantic import ValidationError

from llm_gateway import GatewayConfig
from llm_gateway.errors import redact_secrets

try:
    GatewayConfig(openai_compat_base_url="https://user:hunter2@llm.example.com/v1")
except ValidationError as exc:
    assert "hunter2" not in str(exc)  # rejected, and the password is not echoed
else:
    raise AssertionError("credentials in a base URL must be rejected")

assert "sk-ant-" not in redact_secrets("401 invalid x-api-key sk-ant-api03-abcdefghijklmnopqrstu")
```

The full reference for each feature follows in the sections below.

## Two ways to use it

## 1. As a Python library (in-process, no network hop)

```bash
pip install "llm-gateway @ git+https://github.com/AdamczykMaciej/llm-gateway.git"
```

Requires Python 3.11+ and the current provider SDK majors: `anthropic>=1.5,<2`
and `openai>=3.13,<4` (the OpenAI SDK also drives the Groq and Azure providers). Both are
built on [`httpx2`](https://pypi.org/project/httpx2/) rather than `httpx` — an
HTTP client you hand to either SDK yourself must be an `httpx2` client.

```python
from llm_gateway import complete, GatewayConfig

config = GatewayConfig(
    anthropic_api_key="sk-ant-...",
    groq_api_key="gsk-...",  # optional fallback
    openai_api_key="sk-...",  # optional fallback
)

text = await complete(system="You are a helpful assistant.", prompt="Hi!", config=config)
```

Providers are tried in `config.provider_order` (default
`"anthropic,groq,openai"`); a provider is skipped automatically when its key
is unset or its circuit breaker is open after repeated recent failures.
`GatewayConfig()` with no args reads from environment variables / a `.env`
file (see `.env.example`).

### Token usage: `complete_with_usage()`

`complete()` returns a string, and keeps doing exactly that. To also learn
which provider served the call and what it cost, call
`complete_with_usage()`. It takes the same arguments and returns a
`Completion`:

```python
from llm_gateway import complete_with_usage

result = await complete_with_usage(system="...", prompt="...", config=config)
result.text  # the string complete() would have returned
result.provider  # the provider that actually served, e.g. "groq" after a failover
result.model  # that provider's model
result.usage  # Usage(input_tokens, output_tokens, cache_read_input_tokens, ...)
result.stop_reason  # provider-native: "end_turn", "stop", "max_tokens", ...
```

It's a separate function rather than a `return_usage=True` flag because a
flag would make the return type depend on a runtime value: every caller
would get `str | Completion` and need a cast or `typing.overload`s. Two
functions keep both signatures exact. `chat()` already works this way, and
`complete()` is now just `(await complete_with_usage(...)).text`.

`Usage` means the same thing for every provider:

- `input_tokens` counts **all** prompt tokens, cached or not. Anthropic
  reports uncached, cache-read and cache-write tokens as three separate
  numbers, so the gateway sums them. OpenAI and Groq's `prompt_tokens`
  already include cached tokens.
- `cache_read_input_tokens` and `cache_creation_input_tokens` are the
  subsets of `input_tokens` read from or written to a prompt cache. OpenAI
  and Groq report cache reads as `prompt_tokens_details.cached_tokens` and
  have no cache-write count. `usage.uncached_input_tokens` is the rest.
- When a host reports no usage at all, `usage_reported` is `False` and `cost_usd` is `None`
  (since 0.33.0), never `0.0`.

For Anthropic, that gives the cost of a call as
`uncached_input_tokens × input price + cache_creation_input_tokens × 1.25 ×
input price + cache_read_input_tokens × 0.1 × input price + output_tokens ×
output price` (5-minute cache writes; see Prompt caching below).

**Streaming.** `stream_chat()`'s final chunk carries `usage` (the
`(input, output)` tuple, unchanged), `usage_details` (the same `Usage`) and
`provider`. Anthropic's usage comes from `message_start` and `message_delta`.
OpenAI and Groq streams are always requested with
`stream_options={"include_usage": True}`.

**Tracing.** The `llm_gateway.complete` / `.chat` / `.stream_chat` spans
record `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`,
`gen_ai.usage.cache_read.input_tokens` and
`gen_ai.usage.cache_creation.input_tokens`: counts only, never prompt text.

### Reasoning models and empty replies (0.4.1)

**Empty replies are provider failures.** A reply with no usable text (None,
empty or whitespace content) and no tool calls raises `EmptyCompletionError`
inside that provider's attempt. The error kind is `EMPTY_RESPONSE`: the call
fails over to the next provider, isn't retried on the same one, and **does**
count toward that provider's circuit breaker. An empty reply comes from a
provider/model configuration, not from one caller's input, so the same budget
fails the same way for everyone.

- The error message and the warning log carry provider, model, finish reason
  and reasoning tokens, never content.
- Tool-call replies with null content are unaffected.
- Streams are held back until the first chunk with text or a tool call. A
  stream that ends without either raises before anything reaches the caller,
  so `stream_chat()` can still fail over.
- Before 0.4.1, `complete()` returned `""` for an OpenAI/Groq reply with empty
  content.

**Groq reasoning models get `reasoning_effort="low"`.** Groq's reasoning
models return their reasoning in a separate `reasoning` field. The reasoning
tokens are billed as output and count against the completion budget, so at
Groq's default (medium) effort a small `max_tokens` can be spent entirely on
reasoning. The reply then has empty content and `finish_reason="length"`.

The gateway sends `reasoning_effort: "low"` in `complete()`, `chat()` and
`stream_chat()` to models whose id starts with:

- `openai/gpt-oss-` (and bare `gpt-oss-`), which accept low/medium/high;
- `qwen/qwen3.8-27b`, which accepts none/default/low/medium/high.

Azure deployments get `AZURE_REASONING_EFFORT` (default `low`) instead;
see [Azure AI Foundry](#azure-ai-foundry-042).

Both are listed in [Groq's reasoning docs](https://console.groq.com/docs/reasoning),
checked 2026-09-14. Other models never get the parameter, including Qwen 3.6
27B (none/default only) and MiniMax M2.7 (no effort values documented).

**Reasoning tokens in usage.** `usage.reasoning_tokens` reports the reasoning
share of `output_tokens` and is already included in it. It comes from
OpenAI/Groq `completion_tokens_details.reasoning_tokens` or Anthropic
`output_tokens_details.thinking_tokens`. Spans record it as
`llm_gateway.usage.reasoning_tokens`, and each served call logs it at debug
level on the `llm_gateway` logger.

### Structured output: `output_schema=`

Pass a pydantic model class (or a JSON Schema dict) and get validated data
back:

```python
from pydantic import BaseModel, Field

from llm_gateway import complete_with_usage


class Verdict(BaseModel):
    score: int = Field(ge=0, le=100)
    summary: str


result = await complete_with_usage(
    system="Score the answer.", prompt=answer, config=config, output_schema=Verdict
)
result.parsed  # Verdict(score=..., summary=...)
result.text  # the raw JSON
```

Each provider is asked through its native mechanism:

| Provider  | Request                                                                                          |
|-----------|--------------------------------------------------------------------------------------------------|
| Anthropic | `output_config.format = {"type": "json_schema", "schema": ...}`: [structured outputs][ant-so], generally available, constrained decoding, supported on `claude-haiku-4-5` and newer. The JSON comes back as a text block. |
| OpenAI    | `response_format = {"type": "json_schema", "json_schema": {"name", "strict": true, "schema"}}`  |
| Groq      | the same strict `json_schema` on `openai/gpt-oss-20b` / `openai/gpt-oss-120b`, the models [Groq documents][groq-so] with strict support. Every other model, such as `llama-3.1-8b-instant`, gets JSON mode (`{"type": "json_object"}`) with the schema spelled out in the system prompt. |
| Azure     | the same strict `json_schema` as OpenAI, for every deployment (Azure lists structured outputs for `gpt-oss-120b`). |

| Vertex (Claude) | the same `output_config` as Anthropic, only with `VERTEX_STRUCTURED_OUTPUTS=true`; otherwise routing skips it for `output_schema` calls. |
| Mistral, Gemini | strict `json_schema` through the OpenAI-compatible endpoint. |
| OpenRouter, Hugging Face | JSON mode (`json_object`) with the schema in the system prompt; the reply is validated locally. |
| `openai_compat` | strict `json_schema` if `OPENAI_COMPAT_STRICT_JSON_SCHEMA`, else JSON mode as above. |

Whatever the provider, the reply is parsed and validated by the gateway before
it is returned. A code fence, a sentence around the JSON and a leading BOM are
tolerated; a reply cut off by `max_tokens` raises `OutputTruncatedError` (an
`InvalidOutputError`); nesting beyond the validator's limit is an error. A
pydantic model coerces `"3"` to `3` (pydantic's lax mode), a dict schema rejects
it. A failed `validate=` check raises `InvalidOutputError` with the failing
`paths` (never values); `repair_attempts` re-asks with the invalid reply (at
most 8000 characters) and the failing paths, inside the call's deadline and
attempt budget.

[ant-so]: https://platform.claude.com/docs/en/build-with-claude/structured-outputs
[groq-so]: https://console.groq.com/docs/structured-outputs

Anthropic's docs recommend native structured outputs over forcing a single
tool call. Forced tool use is also rejected when manual extended thinking is
on. So this path doesn't use the forced-tool emulation that `chat()`'s
`response_format` still uses (that path is unchanged in 0.4).

Strict modes accept only part of JSON Schema: every object needs
`additionalProperties: false`, OpenAI also needs every property listed in
`required`, and numeric/length/pattern constraints aren't supported. The
gateway rewrites the schema it *sends* to fit those rules. Your pydantic
model still enforces every constraint when the reply is validated, so a
`le=100` violation is caught locally.

**When the reply is unusable** (not JSON, fails validation, a refusal,
Groq's `400 json_validate_failed`), that provider's attempt fails with
`InvalidOutputError` and the call **fails over to the next provider**. It is
classified `INVALID_OUTPUT`: not retried on the same provider, and **not
counted by the circuit breaker**, because the provider answered and one
caller's hard schema must not take it out of rotation for everyone. If
every provider fails, you get `LLMError` as usual. Error messages name the
failing fields but never include the model's output.

A dict schema gets only a shallow check (top-level type and `required`
keys), since the gateway has no JSON Schema validator dependency. Use a
pydantic model for full validation.

#### Validating a reply yourself: `validate=` and `repair_attempts=` (0.16.0)

`output_schema=` asks the provider for JSON and fails over when the reply is
unusable. `validate=` is a separate, opt-in check of the text that was served,
against a pydantic model or a JSON Schema dict (a subset: `type`, `enum`,
`const`, `required`, `properties`, `additionalProperties: false`, `items`,
`anyOf`/`oneOf`, local `$ref`). It does not change the request, so pair it with
`output_schema=` when you want the provider constrained too.

<!-- example: validate -->
```python
from pydantic import BaseModel
from llm_gateway import InvalidOutputError, complete_with_usage


class Address(BaseModel):
    zip: str


class Person(BaseModel):
    name: str
    address: Address


try:
    result = await complete_with_usage(
        system="Reply with a JSON person.", prompt="Ada, 00-001", validate=Person
    )
    person = result.parsed  # a Person
except InvalidOutputError as e:
    paths = e.paths  # ("address.zip",): field paths, never values
```

A failed check raises `InvalidOutputError` after the provider was already
paid for: **there is no automatic retry and no failover.** `repair_attempts=N`
(default `0`) is the explicit knob: up to N extra paid calls to the provider
that answered, each with the failing paths and its previous reply appended to
the prompt. Usage and cost on the returned `Completion` are summed over all
calls.

### Per-attempt usage hook and first-token timeout (0.17.0)

`on_attempt` is called once per provider **attempt** (after that provider's own
retries): served, failed (the chain moved on or ended) or cancelled. A failed
attempt may still have been billed, so a spend ledger that only reads
`Completion.usage` misses it. Set it on `GatewayConfig(on_attempt=...)` for
every call, or per call on `chat()`, `stream_chat()`, `complete()` and
`complete_with_usage()` (a per-call hook replaces the config one). It may be a
plain function or a coroutine function.

```python
from llm_gateway import AttemptReport, GatewayConfig, complete_with_usage


async def meter(r: AttemptReport) -> None:
    # r.request_id, r.attempt (from 1), r.provider, r.model,
    # r.outcome ("succeeded" | "failed" | "cancelled"), r.error_type,
    # r.usage (Usage or None), r.cost_usd (price table; None if unknown), r.is_fallback
    await ledger.add(r.request_id, r.provider, r.model, r.cost_usd)


config = GatewayConfig(on_attempt=meter)
```

`usage` is what the provider reported for that attempt: a reply that then
failed `output_schema` validation, or a stream that failed after its usage
chunk, still shows it; otherwise it is `None` (as is `cost_usd`). An
early-closed or cancelled stream reports "cancelled". The report holds ids,
numbers and the error's class name only: never prompt or reply text, and never
an error message. A hook that raises is logged by exception type and ignored; it
cannot fail or change the call (a slow hook does delay it, so keep it short).

`first_token_timeout_seconds` (config field or `stream_chat()` argument, default
`None`): if a provider sends no first chunk within it, the attempt fails with
`FirstTokenTimeoutError` (a builtin `TimeoutError`: a provider timeout that
counts for the breaker and is not retried on the same provider) and the chain
moves to the next provider. This is safe because nothing has been yielded yet.
How it combines with the other bounds: before the first chunk the **smallest** of
`first_token_timeout_seconds`, `stream_idle_timeout_seconds` and the remaining
`call_deadline_seconds` applies, so a value above the idle bound changes nothing;
after the first chunk only the idle bound (a gap between chunks) and the
deadline apply, never the first-token timeout. A deadline that runs out still
raises `LLMDeadlineExceeded`. Some providers legitimately hold back the first
normalized chunk until generation ends (structured-output emulation), so leave it
unset for those.

### Mid-stream restart: `restart_on_failure=True` (0.18.0)

By default a provider that dies after it already yielded chunks ends the stream
with its error, because those chunks are out. With `restart_on_failure=True`
(or `GatewayConfig.stream_restart_on_failure`, env `STREAM_RESTART_ON_FAILURE`;
a per-call value wins) `stream_chat()` instead moves to the next provider of the
chain, up to `stream_max_restarts` times (default 1), and yields **one marker
first**: a `StreamDelta` with `restart=True`, no `content` and no
`tool_call_deltas`. Its `provider`/`model` name the provider now serving,
`restart_attempt` counts restarts from 1, `failed_provider` and `failed_error`
(a class name, never a message) say what failed. **Discard everything received
before the marker**, text and partial tool-call fragments alike; the new attempt
streams from the start.

A marker is a normal `StreamDelta` (same type, `restart` defaults to `False`), so
a consumer that only reads `.content` keeps working, but it then keeps the void
text: restart is opt-in for that reason.

Never restarted, the error is raised as before: cancellation or an early close,
a content filter, `StreamTooLargeError` and other invalid output, an invalid
request, the call deadline (which bounds all attempts together), and a restart
count at its limit. The failed provider counts toward its circuit breaker as
usual; `on_attempt` reports every attempt (the failed one with the usage seen so
far); the restarted attempt's span carries `llm_gateway.restart`. If no provider
can take over, the original mid-stream error is raised. The HTTP service never
restarts (the OpenAI wire format has no marker).

```python
from llm_gateway import stream_chat

parts: list[str] = []
async for delta in stream_chat(messages=messages, restart_on_failure=True):
    if delta.restart:
        parts.clear()  # also reset tool-call aggregation and any UI text
        continue
    if delta.content:
        parts.append(delta.content)
```

Migrating a hand-rolled retry (MyInterviewer's `stream_complete`): delete the
`while True` loop, `excluded_providers` / `ProviderPolicy(ignore=...)` and the
`except` branch that re-calls `stream_chat`; call it once with
`restart_on_failure=True` and turn `delta.restart` into your existing
`StreamRestarted(delta.failed_provider)` event, resetting `parts`,
`tool_fragments`, `usage` and the canary filter at that point.

### Request ids and attempt spans (0.16.0)

`chat()`, `stream_chat()`, `complete()` and `complete_with_usage()` take
`request_id=` (1-128 of letters, digits, `. _ : -`; anything else is an
`InvalidRequestError`) and generate one when omitted. It is returned as
`ChatResult.request_id` / `Completion.request_id` (on streams, the usage
chunk's `StreamDelta.request_id`), and is on the call span as
`llm_gateway.request_id`. Each provider attempt also gets a child span,
`llm_gateway.attempt`, with `llm_gateway.request_id`, `llm_gateway.attempt`
(1, 2, ... across the failover chain), `gen_ai.provider.name` (`gen_ai.system` is a deprecated alias),
`gen_ai.request.model`, `llm_gateway.outcome` (`ok` or the error class, e.g.
`timeout`, `rate_limited`), `llm_gateway.latency_ms` and the token counts.
Spans carry ids, classes and counts only: no prompts, replies, error text or
keys.

<!-- example: request_id -->
```python
from llm_gateway import complete_with_usage

result = await complete_with_usage(
    system="Be brief.", prompt="Hi", request_id=f"order-{order_id}-step-2"
)
assert result.request_id == f"order-{order_id}-step-2"  # same id on every span
```

Reuse your own correlation id (an order id, an incoming `X-Request-ID`) to find
every attempt of one logical call in your traces. A repair call made by
`repair_attempts=` shares the id. Ids are not required to be unique: the
gateway does not deduplicate on them.

### Prompt caching: `cache_system=True`

```python
from llm_gateway import complete_with_usage

result = await complete_with_usage(
    system=LONG_STATIC_INSTRUCTIONS, prompt=user_input, config=config, cache_system=True
)
result.usage.cache_creation_input_tokens  # > 0 on the first call
result.usage.cache_read_input_tokens  # > 0 on later calls within the TTL
```

On Anthropic, `system` is sent as one text block with
`cache_control: {"type": "ephemeral"}` (the default 5-minute TTL), **but only
when it can actually be cached**. Minimum cacheable prompt lengths from
[Anthropic's prompt-caching docs][ant-pc] (checked 2026-09-14):

| Model                                                              | Minimum tokens |
|--------------------------------------------------------------------|---------------:|
| Claude Opus 5, Fable 5 / 5.1, Mythos 5 / 5.1                       | 512            |
| Claude Opus 4.8, Sonnet 5, Sonnet 4.6, Sonnet 4.5, Opus 4.1, Opus 4, Sonnet 4 | 1,024 |
| Claude Opus 4.7, Mythos Preview, Haiku 3.5                         | 2,048          |
| Claude Haiku 5.5                                                   | 512            |
| **Claude Haiku 4.5** (the default `CLAUDE_MODEL`), Opus 4.6, Opus 4.5 | **4,096**   |

[ant-pc]: https://platform.claude.com/docs/en/build-with-claude/prompt-caching

The docs: *"Shorter prompts cannot be cached, even if marked with
`cache_control`. Any requests to cache fewer than this number of tokens will
be processed without caching, and no error is returned."* The gateway checks
a local estimate (3 characters per token, deliberately generous) against the
table and leaves the request unchanged below it. An overestimate only sends
a marker the API ignores. Counting exactly with `messages.count_tokens`
would add a separate API request, and its latency, to every call, which
costs more than the check saves. Unknown models get the largest minimum
(4,096).

**When it saves money.** From the same docs, a 5-minute cache write costs
**1.25×** the base input price (a 1-hour write costs 2×; the gateway uses
5 minutes), and a cache read costs **0.1×**. For a cacheable prefix of *N*
tokens:

- one call with no reuse inside 5 minutes: 1.25*N* instead of *N*, so
  **25% more** on that prefix;
- two calls inside 5 minutes: 1.25*N* + 0.1*N* = 1.35*N* instead of 2*N*,
  **32.5% less**;
- *k* calls: 1.25*N* + 0.1(*k*−1)*N* instead of *kN*, approaching a 90%
  saving on the prefix.

So turn it on for a long, byte-identical system prompt that repeats within
minutes (for example, several answers scored in one practice session). Leave
it off for prompts that change per request or are rarely repeated. Anything
that varies (user input, per-request data) belongs in `prompt`, not
`system`.

OpenAI and Groq cache long prompt prefixes automatically, as Azure does for
the deployments that support prompt caching. `cache_system` changes nothing
in their requests, and their hits show up as
`usage.cache_read_input_tokens`.

### Prompt caching when streaming (0.13.0)

`stream_chat()` takes the same `cache_system=True`. Because `messages` can hold
several system messages, you choose the cacheable part by ordering them: the
**first** system message is the static prefix and gets
`cache_control: {"type": "ephemeral"}`; every later system message is sent
after the breakpoint, uncached. A lone system message is cached whole. The
minimum-length rule above applies to the first message.

```python
from llm_gateway import stream_chat

async for chunk in stream_chat(
    messages=[
        {"role": "system", "content": STATIC_INSTRUCTIONS},  # cached
        {"role": "system", "content": per_request_context},  # not cached
        {"role": "user", "content": answer},
    ],
    cache_system=True,
):
    if chunk.usage_details:  # final chunk
        chunk.usage_details.cache_creation_input_tokens
        chunk.usage_details.cache_read_input_tokens
```

Anthropic and Claude on Vertex honour it; every other provider ignores it.

### Azure AI Foundry (0.4.2)

The `azure` provider calls a model deployment through the
[Azure OpenAI v1 API][az-v1] with the plain openai SDK and Azure's base URL:
no `api-version` parameter and no `AzureOpenAI` client. It was added for
`gpt-oss-120b`, which Azure lists with the Chat Completions API, streaming,
function calling, structured outputs and reasoning (Preview; deploying it
needs a Foundry project) in [Foundry Models sold by Azure][az-models].

```bash
pip install "llm-gateway[azure] @ git+https://github.com/AdamczykMaciej/llm-gateway.git"
```

```python
from llm_gateway import GatewayConfig

config = GatewayConfig(
    azure_endpoint="https://my-resource.services.ai.azure.com",
    azure_model="gpt-oss-120b",  # the deployment name
    provider_order="anthropic,azure,groq,openai",
)
```

`azure` is not in the default `provider_order`; add it where you want it.

| Setting (env var = upper case) | Default | |
|---|---|---|
| `azure_endpoint` | — | `https://<resource>.openai.azure.com` or `https://<resource>.services.ai.azure.com`, with or without a trailing `/openai/v1` and slash. Normalized to `…/openai/v1/`. A Foundry project endpoint (`…/api/projects/<project>`) gets `/openai/v1/` appended the same way. |
| `azure_model` | — | The **deployment name**, sent as `model` and reported as `Completion.model`. |
| `azure_auth` | `entra` | `entra` or `api_key`. Any other value fails config validation. |
| `azure_api_key` | — | The resource key. Used only with `azure_auth=api_key`. |
| `azure_managed_identity_client_id` | — | Entra only: the client id of a user-assigned managed identity. Unset means `DefaultAzureCredential`. |
| `azure_reasoning_effort` | `low` | Sent as `reasoning_effort` on every azure request. `low`, `medium`, `high`, or `""` to omit the parameter. |
| `azure_max_tokens_param` | `max_completion_tokens` | The request field that carries the token budget: `max_completion_tokens` or `max_tokens`. Any other value fails config validation. |

The provider counts as configured when `azure_endpoint` and `azure_model` are
set, and, for `api_key` auth, `azure_api_key`. With Entra auth nothing is
checked at startup: a missing or broken identity fails the call instead (see
below), and the chain moves on.

**Authentication.**

- `entra` (default): Microsoft Entra ID tokens for the scope
  `https://ai.azure.com/.default`, from azure-identity's async
  `get_bearer_token_provider`. `AsyncOpenAI` awaits a callable `api_key`
  before every request, and the token provider caches the token and
  refreshes it before it expires. The credential is
  `ManagedIdentityCredential(client_id=...)` when
  `azure_managed_identity_client_id` is set, else `DefaultAzureCredential()`.
  Give that identity the **Cognitive Services OpenAI User** role on the
  resource. This needs the `[azure]` extra (azure-identity, plus aiohttp,
  the HTTP transport its async credentials use). Without it, each azure
  call fails with `ProviderAuthError` (logged once) and fails over; nothing
  else in the gateway imports azure-identity.
- `api_key`: the SDK sends the key as `Authorization: Bearer <key>`, like
  Microsoft's own `OpenAI(api_key=..., base_url=".../openai/v1/")` example.
  The v1 API accepts a key in either `api-key` or `Authorization`
  ([v1 OpenAPI spec][az-spec]).

A token that can't be acquired (`ClientAuthenticationError`,
`CredentialUnavailableError`) raises `ProviderAuthError`, classified `AUTH`:
not retried, fails over, counts toward the breaker. Its message names the
exception type and never includes a token or key. Cached credentials are
closed by `await llm_gateway.providers.azure.aclose()`, which the HTTP
service calls on shutdown.

**Requests.** Everything else works like the OpenAI provider: the same
`REQUEST_TIMEOUT_SECONDS`, `STREAM_IDLE_TIMEOUT_SECONDS` and
`SDK_MAX_RETRIES`, and `SSL_VERIFY=false` (which also turns off certificate
checks for the Entra credential's token requests). Structured output uses
strict `json_schema` ([Azure structured outputs][az-so]). Streams request
`stream_options={"include_usage": true}`. Usage comes from
`prompt_tokens`, `completion_tokens`,
`completion_tokens_details.reasoning_tokens` and
`prompt_tokens_details.cached_tokens`, under provider `azure`. The token
budget goes in the field named by `azure_max_tokens_param`. The default,
`max_completion_tokens`, suits reasoning deployments: gpt-oss and the o-series
need it, and it covers reasoning plus visible tokens. Set `max_tokens` if a
deployment rejects it. The gateway doesn't verify which field a given
deployment accepts.

**`reasoning_effort`.** Same reason as Groq: at a reasoning model's default
effort, a small `max_tokens` can go entirely to reasoning and leave empty
content. Deployment names are arbitrary, so the gateway can't recognise a
reasoning model by name the way it does on Groq; the setting applies to every
azure request instead. The v1 chat-completions request schema defines
`reasoning_effort`, and Azure lists `gpt-oss-120b` with reasoning. Azure's
[reasoning models page][az-reasoning] gives accepted values only for Azure
OpenAI GPT and o-series models, not gpt-oss; `low`/`medium`/`high` are the
levels gpt-oss itself defines. Set `AZURE_REASONING_EFFORT=""` for a
deployment of a non-reasoning model, which may reject the parameter.

**Empty replies and content filtering** ([Azure content filtering][az-cf]):

- A prompt blocked by the content filter returns HTTP 400 with
  `error.code = "content_filter"`. That is `INVALID_REQUEST`: it fails over,
  isn't retried, and doesn't count toward the breaker, since it's about the
  caller's prompt, not the provider's health. The same applies when a stream
  is opened.
- A completion blocked by the filter returns 200 with
  `finish_reason: "content_filter"` and no content. That is an empty reply
  (`EmptyCompletionError`) classified `INVALID_OUTPUT`: it fails over and does
  not count toward the breaker, because whether the filter fires depends on
  what the caller sent, so one user's trigger text must not take Azure out of
  rotation for everyone (a budget-exhausted empty reply, `finish_reason:
  "length"`, still counts). The same holds for Gemini `SAFETY`, Anthropic
  `refusal` and a 200 with no choices. A stream that ends that way before
  any text fails over too. A stream the filter cuts off after text has
  already reached the caller just ends with `finish_reason: "content_filter"`.

**Troubleshooting: repeated 400 failovers.** If the logs show repeated `azure`
`INVALID_REQUEST` (400) failovers right after you enable the provider, the
likely cause is `azure_reasoning_effort` or `azure_max_tokens_param` not
matching the deployment's model. Set `AZURE_REASONING_EFFORT=""` and/or
`AZURE_MAX_TOKENS_PARAM=max_tokens`. A 400 never trips the breaker, so a
mismatch doesn't take azure out of rotation: every call pays a failed Azure
round trip before failing over.

**Data residency.** The deployment's SKU decides where inference is
processed. gpt-oss-120b is currently offered only as GlobalStandard
(processed in any Azure region). For EU-only processing, use a Data Zone
Standard deployment of a model that supports it (e.g. Mistral or DeepSeek
models listed in Microsoft's Data Zone tables) and set
`azure_reasoning_effort` to `""` for non-reasoning models. Choosing the
deployment type and region is the operator's responsibility; the gateway
only calls the endpoint it's given.

[az-v1]: https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle
[az-models]: https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure
[az-spec]: https://github.com/Azure/azure-rest-api-specs/blob/main/specification/ai/data-plane/OpenAI.v1/azure-v1-v1-generated.json
[az-so]: https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/structured-outputs
[az-reasoning]: https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/reasoning
[az-cf]: https://learn.microsoft.com/en-us/azure/foundry-classic/foundry-models/concepts/content-filter

### Claude on Google Vertex AI (0.6.0)

The `vertex` provider serves Anthropic's Claude through Google Cloud Vertex AI
(Google's docs now call it *Gemini Enterprise Agent Platform*). It is the same
model family as the `anthropic` provider, billed through Google Cloud instead of
Anthropic, so an Anthropic spend limit or outage doesn't take it down with it.
Requests go through the Anthropic SDK's `AsyncAnthropicVertex` and the
`anthropic` provider's own request code: the request body is identical apart
from `model` (which moves into the URL) and `anthropic_version:
vertex-2023-10-16` ([Claude on Vertex AI][vx-anthropic]). Prompt caching,
structured output, usage, `cost_usd` and the empty-reply guard all behave as
they do for `anthropic`.

```bash
pip install "llm-gateway[vertex] @ git+https://github.com/AdamczykMaciej/llm-gateway.git"
# Workload Identity Federation from an Azure managed identity also needs azure-identity:
pip install "llm-gateway[vertex,azure] @ git+https://github.com/AdamczykMaciej/llm-gateway.git"
```

```python
from llm_gateway import GatewayConfig

config = GatewayConfig(
    vertex_project_id="my-vertex-project",
    provider_order="anthropic,vertex,groq",  # vertex isn't in the default order
)
```

| Setting (env var = upper case) | Default | |
|---|---|---|
| `vertex_project_id` | — | The Google Cloud project id. |
| `vertex_location` | `europe-west1` | `global`, a multi-region (`eu`, `us`) or a region. Anything else fails config validation. |
| `vertex_model` | `claude-haiku-4-5@20251001` | The Vertex model id. Google's model card also lists it as `claude-haiku-4-5`. |
| `vertex_credentials_file` | — | Path to a credential configuration file, e.g. an `external_account` config for Workload Identity Federation. It holds no key. Empty = Application Default Credentials. |
| `vertex_impersonate_service_account` | — | A service account email to act as. |
| `vertex_azure_app_id_uri` | — | Workload Identity Federation from an Azure managed identity: the Entra application ID URI the pool provider accepts as audience. Needs an `external_account` `vertex_credentials_file` and the `[azure]` extra. |
| `vertex_azure_managed_identity_client_id` | — | With `vertex_azure_app_id_uri`: the client id of a user-assigned managed identity. Empty = the system-assigned identity. |
| `vertex_structured_outputs` | `false` | Send `output_schema` calls to Vertex. Enable **only after** the organization policy `constraints/vertexai.allowedPartnerModelFeatures` allows `publishers/anthropic/models/claude-haiku-4-5:structured_outputs` on the project (see [Features](#features)). While `false`, routing skips `vertex` for `output_schema` calls. |

The provider counts as configured when `vertex_project_id` and `vertex_model`
are set. Bad values fail at startup: a malformed location, project id or
service account, an unreadable or non-JSON credentials file, a service-account
key file, and inconsistent Azure or impersonation settings.

#### EU endpoints: what is actually guaranteed

Facts from Google's docs as of 2026-09-14:

- **Claude Haiku 4.5 is GA** (released 2025-10-15, retirement "not sooner than"
  2026-10-15). Its regions are **`us-east5`, `europe-west1` and the global
  endpoint** ([model card][vx-haiku], updated 2026-09-03).
- **There is no `eu` multi-region endpoint for Haiku 4.5.** Google's locations
  tables tick only `europe-west1` in Europe for it and nothing under the US/EU
  multi-region columns ([locations][vx-locations]). The pricing page has no
  Haiku 4.5 rows under its "EU Multi-Region" tab ([pricing][vx-pricing]). The
  quota table lists only `us-east5`, `europe-west1` and global for it
  ([quotas][vx-quotas]). Anthropic's page shows the multi-region endpoints for
  newer models ([Claude on Vertex AI][vx-anthropic]). That is why
  `vertex_location` defaults to `europe-west1`. `eu` is still accepted for
  newer models; with Haiku 4.5 expect a 4xx, which fails over without tripping
  the breaker.
- **Processing location.** A regional endpoint "ensure[s] that ML processing
  remains entirely within the broader multi-regional or country jurisdiction
  associated with that region" ([data residency][vx-residency], updated
  2026-09-09). For Haiku 4.5, the model card gives ML processing for
  `europe-west1` as "Europe: Multi-region". The quota page says "ML processing
  for all available Anthropic models occurs … within the EU when requests are
  made to regionally-available APIs in Europe". So the commitment is **EU
  processing, not in-country (Belgium) processing**. The EU multi-region
  boundary covers EU member states only and excludes the UK and Switzerland.
- **The global endpoint** routes and processes "anywhere globally" and gives
  "no regional isolation or data residency guarantees".

The library asserts none of this for you: `vertex` starts with
`region=unknown` like every provider (see the EU-only example below).

#### Pricing

USD per 1M tokens for Claude Haiku 4.5 ([pricing][vx-pricing]):

| | Input | Output | 5-min cache write | 1-h cache write | Cache hit |
|---|---|---|---|---|---|
| Global endpoint | 1.00 | 5.00 | 1.25 | 2.00 | 0.10 |
| `europe-west1` / `us-east5` | 1.10 | 5.50 | 1.375 | 2.20 | 0.11 |

Regional and multi-region endpoints carry a 10% premium over global for Claude
Sonnet 4.5 and newer models, Haiku 4.5 included ([Claude on Vertex AI][vx-anthropic]).
`DEFAULT_PRICES` holds the global rates under `vertex/claude-haiku-4-5@20251001`
and `vertex/claude-haiku-4-5`, and `lookup_price()` multiplies them by
`pricing.VERTEX_REGIONAL_PREMIUM` (1.1) whenever `vertex_location` isn't
`global`. Worst-case estimates, `max_cost_usd` and `cost_usd` all use that
price. A `MODEL_PRICES` entry for a `vertex/...` key is used as given, with no
premium added. 1-hour cache writes aren't modelled, as for `anthropic`.

#### Features

Google lists function calling, prompt caching (5-minute and 1-hour),
extended thinking, batch predictions and token counting for Haiku 4.5
([model card][vx-haiku]), and structured outputs for every Claude 4.5 and
later model ([structured outputs][vx-so], updated 2026-09-11). Anthropic's
feature table marks the same features as available on Google Cloud
([features overview][claude-features]). Not supported on Vertex: URL sources
for images and documents, the Files API, server-side tools (code execution,
web fetch), the MCP connector and server-side `fallbacks`. The gateway uses
none of these, with one exception: an `image_url` with an `https://` URL
becomes a URL image source, which Vertex rejects (a 400 that fails over).
Send images as `data:` URIs.

Two operator-side switches:

- **Enable the model**: open the Claude Haiku 4.5 model card in Model Garden
  and click **Enable** ([use Claude][vx-use]).
- **Structured outputs are off twice by default.** For projects in an
  organization, Google denies the `structured_outputs` feature until the
  policy `constraints/vertexai.allowedPartnerModelFeatures` allows it
  ([structured outputs][vx-so], [controlling model access][vx-policy]). The
  gateway's own `VERTEX_STRUCTURED_OUTPUTS` also defaults to `false`: vertex
  then reports structured output as unsupported, and routing skips it for
  every `output_schema` call before any request. It doesn't pay a 400, doesn't
  touch the breaker, and needs no `POLICY_REQUIRE_PARAMETERS`. Set
  `VERTEX_STRUCTURED_OUTPUTS=true` only **after** the policy on the project
  allows `publishers/anthropic/models/claude-haiku-4-5:structured_outputs` (or
  a broader `publishers/anthropic/models/claude-haiku-4-5` or
  `publishers/anthropic`):

  ```yaml
  name: projects/PROJECT_ID/policies/vertexai.allowedPartnerModelFeatures
  spec:
    rules:
    - values:
        allowedValues:
        - publishers/anthropic/models/claude-haiku-4-5:structured_outputs
  ```

  `chat()`'s `response_format` uses a forced tool call rather than structured
  outputs, so it is served by Vertex either way.

Capabilities mirror `anthropic` for the same model id (`@version` suffixes
included): tools, images and streaming for Haiku 4.5, and strict structured
output only with `VERTEX_STRUCTURED_OUTPUTS=true`.

#### Authentication

No API key and no service-account key. The SDK sends a Google OAuth access
token, asks google-auth before every request whether it has expired, and
refreshes it in a worker thread when it has. Credentials are built on first
use, also in a worker thread:

- **Application Default Credentials** (no `vertex_credentials_file`): an
  attached service account on Google Cloud, or `gcloud auth
  application-default login` locally. ADC that resolves to a service-account
  key (`GOOGLE_APPLICATION_CREDENTIALS` pointing at a key file) is refused.
- **`vertex_credentials_file`**: `external_account` (Workload Identity
  Federation), `external_account_authorized_user`, `authorized_user` or
  `impersonated_service_account` (unless its source is a key). Each is loaded
  with its type-specific google-auth loader, never
  `load_credentials_from_dict()`. That function is deprecated upstream, and
  for `external_account` it also resolves a project id over the network.
- **`vertex_impersonate_service_account`**: for an `external_account` config it
  becomes the config's `service_account_impersonation_url` (the STS flow
  `gcloud ... --service-account` writes, which needs `roles/iam.workloadIdentityUser`
  on the service account). Any other source is wrapped in
  `impersonated_credentials.Credentials`, which needs
  `roles/iam.serviceAccountTokenCreator`.

Failures to load or refresh credentials (`DefaultCredentialsError`,
`RefreshError`, `TransportError`), a failed Azure managed-identity token, and a
missing `[vertex]` or `[azure]` extra all raise `ProviderAuthError`: AUTH, not
retried, fails over, counts toward the breaker. The message names the exception
type and never includes a token or the STS/Entra error text. The missing-extra
error is logged once. Nothing else in the gateway imports google-auth.

#### Workload Identity Federation from Azure Container Apps

A container app with a managed identity reaches Vertex without any Google
key. The identity gets a Microsoft Entra token for an Entra application,
Google STS exchanges it for a federated token, and that token impersonates a
service account allowed to call Vertex
([WIF with AWS or Azure][wif-azure], updated 2026-09-10).

Why the library supplies the Azure token itself: `gcloud ... create-cred-config
--azure` writes a URL-sourced config that reads the VM Instance Metadata
Service (`http://169.254.169.254/metadata/identity/oauth2/token` with a static
`Metadata: True` header, [AIP-4117][aip-4117]). Container Apps documents a
different identity endpoint, `IDENTITY_ENDPOINT`, with an `X-IDENTITY-HEADER`
whose value "is rotated by the platform" ([Container Apps managed
identity][aca-mi]). A static config can't send that header. With
`vertex_azure_app_id_uri` set, the gateway drops the config's
`credential_source` and hands google-auth a subject-token supplier (google-auth
2.29.0+) that calls azure-identity's `ManagedIdentityCredential` for
`<app id uri>/.default`, so the token comes from whichever managed identity
endpoint the host exposes.

One-time setup (documentation only; the gateway runs none of this):

1. **Entra ID**: create an application, set its Application ID URI (e.g.
   `api://gcp-vertex-wif`), and note the tenant id. Assign the container app a
   managed identity and note its **object (principal) id**; for a user-assigned
   identity, also note its **client id**. By default any identity in the tenant
   can get tokens for the application: require app role assignment and assign
   the managed identity if you want to restrict that.
2. **Google Cloud**:

```bash
PROJECT_ID=my-vertex-project
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
TENANT_ID=00000000-0000-0000-0000-000000000000   # Entra tenant
APP_ID_URI=api://gcp-vertex-wif
MI_OBJECT_ID=11111111-1111-1111-1111-111111111111  # the managed identity's object id
SA=llm-gateway-vertex@$PROJECT_ID.iam.gserviceaccount.com

gcloud services enable aiplatform.googleapis.com iam.googleapis.com \
  cloudresourcemanager.googleapis.com iamcredentials.googleapis.com sts.googleapis.com \
  --project "$PROJECT_ID"

gcloud iam workload-identity-pools create azure-pool \
  --project "$PROJECT_ID" --location=global --display-name="Azure workloads"

# The issuer must match the `iss` claim of the managed identity's token
# (decode one to check; v1 tokens use https://sts.windows.net/<tenant>/).
gcloud iam workload-identity-pools providers create-oidc azure-aca \
  --project "$PROJECT_ID" --location=global --workload-identity-pool=azure-pool \
  --issuer-uri="https://sts.windows.net/$TENANT_ID/" \
  --allowed-audiences="$APP_ID_URI" \
  --attribute-mapping="google.subject=assertion.sub" \
  --attribute-condition="assertion.sub=='$MI_OBJECT_ID'"

gcloud iam service-accounts create llm-gateway-vertex --project "$PROJECT_ID"
# Call Claude on Vertex (Agent Platform User, formerly Vertex AI User).
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$SA" --role=roles/aiplatform.user
# Let the federated managed identity impersonate the service account.
gcloud iam service-accounts add-iam-policy-binding "$SA" --project "$PROJECT_ID" \
  --role=roles/iam.workloadIdentityUser \
  --member="principal://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/azure-pool/subject/$MI_OBJECT_ID"

gcloud iam workload-identity-pools create-cred-config \
  "projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/azure-pool/providers/azure-aca" \
  --service-account="$SA" --azure --app-id-uri="$APP_ID_URI" \
  --output-file=vertex-wif.json
```

Then enable Claude Haiku 4.5 in Model Garden and check the quota (below).
`roles/aiplatform.user` is "Agent Platform User" in the [access control
reference][vx-iam].

`vertex-wif.json` has this shape ([AIP-4117][aip-4117]). It is not a secret:
it names the pool, the audience and the service account, and contains no key.

```json
{
  "type": "external_account",
  "audience": "//iam.googleapis.com/projects/PROJECT_NUMBER/locations/global/workloadIdentityPools/azure-pool/providers/azure-aca",
  "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
  "token_url": "https://sts.googleapis.com/v1/token",
  "service_account_impersonation_url": "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/llm-gateway-vertex@my-vertex-project.iam.gserviceaccount.com:generateAccessToken",
  "credential_source": {
    "url": "http://169.254.169.254/metadata/identity/oauth2/token?api-version=2018-02-01&resource=api://gcp-vertex-wif",
    "headers": {"Metadata": "True"},
    "format": {"type": "json", "subject_token_field_name": "access_token"}
  }
}
```

3. **The app** provides the file, the settings and the extras:

```bash
pip install "llm-gateway[vertex,azure] @ git+https://github.com/AdamczykMaciej/llm-gateway.git"
PROVIDER_ORDER=anthropic,vertex,groq
VERTEX_PROJECT_ID=my-vertex-project
VERTEX_LOCATION=europe-west1
VERTEX_CREDENTIALS_FILE=/app/config/vertex-wif.json
VERTEX_AZURE_APP_ID_URI=api://gcp-vertex-wif
VERTEX_AZURE_MANAGED_IDENTITY_CLIENT_ID=<client id of the user-assigned identity>  # omit for system-assigned
```

`VERTEX_IMPERSONATE_SERVICE_ACCOUNT` isn't needed here because the config
already names the service account. If you set it, it must match. Prefer
`VERTEX_CREDENTIALS_FILE` over `GOOGLE_APPLICATION_CREDENTIALS`: ADC loads an
`external_account` config through the generic loader, which also looks up a
project id over the network.

#### Quota and troubleshooting

Claude on Vertex has per-project, per-location quotas (requests per minute,
input and output tokens per minute) for the base model `anthropic-claude-haiku`
([quotas][vx-quotas]). A fallback is only useful if its quota can absorb your
primary's traffic: check the project's actual limits for `europe-west1` on
the Quotas page, and request an increase there before relying on it. New
projects often start low.

- **429 `RESOURCE_EXHAUSTED`**: quota. RATE_LIMITED, fails over immediately,
  counts toward the breaker.
- **404 `NOT_FOUND`**: the model isn't enabled in Model Garden, or isn't offered
  in `vertex_location` (e.g. `eu` for Haiku 4.5). **400 `INVALID_ARGUMENT` /
  `FAILED_PRECONDITION`**: a request Vertex rejects, e.g.
  `VERTEX_STRUCTURED_OUTPUTS=true` before the organization policy allows the
  feature, or a URL image. Both are INVALID_REQUEST:
  they fail over and never trip the breaker, so every call pays the round trip.
- **401/403**: the service account lacks `roles/aiplatform.user`, or an
  organization policy blocks the model. AUTH, counts toward the breaker.
- **`ProviderAuthError`**: credentials couldn't be loaded or refreshed
  (pool/provider audience, issuer, attribute condition, `roles/iam.workloadIdentityUser`,
  the Entra app's audience), or an extra is missing.

Timeouts, retries (`SDK_MAX_RETRIES=0`; the gateway owns retries) and the
breaker work as for every provider. `SSL_VERIFY=false` affects only the Vertex
API connection, not google-auth's or azure-identity's token requests. Cached
clients and managed-identity credentials are closed by
`await llm_gateway.providers.vertex.aclose()`, which the HTTP service calls on
shutdown. `GET /v1/models` lists `vertex/<vertex_model>` with its
configured/available state.

[vx-openai]: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/call-vertex-using-openai-library
[vx-anthropic]: https://platform.claude.com/docs/en/build-with-claude/claude-on-vertex-ai
[vx-haiku]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/haiku-4-5
[vx-locations]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/locations
[vx-residency]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/data-residency
[vx-quotas]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/quotas
[vx-pricing]: https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing
[vx-so]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/structured-outputs
[vx-use]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/use-claude
[vx-policy]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/control-model-access
[vx-iam]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/general/access-control
[claude-features]: https://platform.claude.com/docs/en/build-with-claude/overview
[wif-azure]: https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-other-clouds
[aip-4117]: https://google.aip.dev/auth/4117
[aca-mi]: https://learn.microsoft.com/en-us/azure/container-apps/managed-identity

### Provider policy and cost controls (0.5.0)

The gateway can restrict *which* providers may process a call, based on
where and how they process prompts, what the request needs, and what it may
cost. The controls are modelled on OpenRouter's provider routing (`zdr`,
`data_collection`, `only`/`ignore`, `require_parameters`, `max_price`,
`sort`) and run in-process. They **fail closed**: when no provider
qualifies, the call raises before any network request, and failover (streams
included) never falls back to an excluded provider.

> **Provider metadata is operator-asserted.** The library does not know or
> verify any vendor's processing region, retention, training use or
> contracts. Every fact comes from your configuration and should come from
> your signed agreements (DPA, zero-data-retention terms, the region of the
> deployment you actually use), not from a vendor's marketing page. A
> provider without metadata is `region=unknown`, `retention=unknown`,
> `trains_on_data=true`, `dpa=false`, and fails every requirement below.

**1. Assert what your contracts say**, per provider id (`anthropic`, `groq`,
`openai`, `azure`), as JSON in `PROVIDER_METADATA`, or as
`provider_metadata={...}` (dicts or `ProviderMetadata`) in code:

| Field | Values | Default |
|---|---|---|
| `region` | a short lowercase code: `eu`, `us`, `global`, ... | `unknown` |
| `retention` | `zero`, `abuse_monitoring_30d`, `unknown` | `unknown` |
| `trains_on_data` | `true` / `false` | `true` |
| `dpa` | `true` / `false` | `false` |
| `notes` | free text, e.g. which agreement or deployment backs the entry | `""` |

Unknown provider ids, unknown fields and invalid values fail at startup
(`GatewayConfig()` raises a `ValidationError`).

**2. Set the policy.** The global policy comes from `POLICY_*` settings.
Every call can pass `policy=ProviderPolicy(...)` to `complete()`,
`complete_with_usage()`, `chat()` and `stream_chat()`:

| Requirement | A provider qualifies when |
|---|---|
| `residency="eu"` | its asserted `region` is exactly `eu` (`global` does not match) |
| `require_zero_retention` | `retention` is `zero` |
| `forbid_training` | `trains_on_data` is `false` |
| `require_dpa` | `dpa` is `true` |
| `only` / `ignore` | its id is in `only` (when set) and not in `ignore` |
| `require_parameters` | its model is known to support every feature the request uses (below) |
| `max_cost_usd` | its estimated worst-case cost for the call is within the cap (below) |

**A per-call policy can only narrow the global one.** Flags are OR-ed, `only`
lists intersect (disjoint lists allow nothing), `ignore` lists union, the
lower cost cap wins, and both budget checks must allow. A per-call residency
that differs from the global one raises `PolicyViolationError`. `sort` only
orders providers that already qualify, so a per-call `sort` wins. The policy
also applies to `force_provider` (`model="<provider>/<model>"` over HTTP).

#### EU-only example

Only an Azure deployment in an EU Data Zone (here `mistral-medium-3-5`) may
see prompts. Assert only what your Azure agreement says; the retention value
below is a placeholder to replace with yours:

```bash
PROVIDER_ORDER=azure,anthropic,groq,openai
AZURE_ENDPOINT=https://my-resource.services.ai.azure.com
AZURE_MODEL=mistral-medium-3-5  # an EU Data Zone Standard deployment
AZURE_REASONING_EFFORT=""        # not a reasoning model
POLICY_RESIDENCY=eu
POLICY_REQUIRE_DPA=true
POLICY_FORBID_TRAINING=true
PROVIDER_METADATA='{"azure": {"region": "eu", "retention": "abuse_monitoring_30d",
  "trains_on_data": false, "dpa": true,
  "notes": "mistral-medium-3-5, EU Data Zone deployment, Microsoft DPA"}}'
```

`anthropic`, `groq` and `openai` have no metadata, so they are excluded
before any call. If the Azure deployment fails, the call raises `LLMError`
instead of failing over to them. A `gpt-oss-120b` deployment on Azure is
GlobalStandard only (no EU Data Zone), so its honest metadata is
`"region": "global"`, which `POLICY_RESIDENCY=eu` excludes. The library
doesn't assert that either: `azure` defaults to `region=unknown` like every
other provider.

The same in code, with a per-call cost cap on top:

```python
from llm_gateway import GatewayConfig, PolicyViolationError, ProviderPolicy, complete_with_usage

config = GatewayConfig(
    provider_metadata={
        "azure": {
            "region": "eu",
            "retention": "abuse_monitoring_30d",
            "trains_on_data": False,
            "dpa": True,
        }
    },
    policy_residency="eu",
    policy_require_dpa=True,
    policy_forbid_training=True,
)
try:
    result = await complete_with_usage(
        system="Score the answer.",
        prompt=answer,
        config=config,
        policy=ProviderPolicy(max_cost_usd=0.02),
    )
except PolicyViolationError as e:
    e.exclusions  # {"anthropic": ("region=unknown does not match residency=eu", ...), ...}
```

#### EU-only example with Vertex

Claude on Vertex's `europe-west1` endpoint processes prompts inside the EU
(see [Claude on Google Vertex AI](#claude-on-google-vertex-ai-060)). Assert that,
and only what your Google Cloud agreement says for the rest:

```bash
PROVIDER_ORDER=anthropic,vertex,groq
VERTEX_PROJECT_ID=my-vertex-project
VERTEX_LOCATION=europe-west1
POLICY_RESIDENCY=eu
POLICY_REQUIRE_DPA=true
PROVIDER_METADATA='{"vertex": {"region": "eu", "dpa": true,
  "notes": "Claude Haiku 4.5 on Vertex AI europe-west1, Google Cloud DPA"}}'
```

`anthropic` and `groq` have no metadata, so every call goes to Vertex only, and
a Vertex failure raises `LLMError` instead of leaving the EU. Assert
`"region": "eu"` only for an EU regional endpoint (or `eu` for a model that
offers it). With `VERTEX_LOCATION=global`, the honest metadata is
`"region": "global"`, which `POLICY_RESIDENCY=eu` excludes. Without a residency
policy, the same `PROVIDER_ORDER` makes Vertex a plain, separately billed
fallback for `anthropic`.

#### Capability filter

Before calling, the gateway skips a provider whose model is **known** not to
support a feature the request uses: `output_schema`, `tools` (unless
`tool_choice="none"`), image input, or streaming. Before 0.5 such a request
went out, got a 400, and failed over. With `require_parameters`, it also
skips models whose support is **unknown**, and Groq models that only have
JSON mode (anything but `openai/gpt-oss-20b` / `-120b`, from
`providers/groq.py`) for `output_schema`. The table lives in
`llm_gateway/capabilities.py`. It records only facts from the vendors' docs.
Azure deployment names are the operator's choice, so an `azure` deployment
is recognized only when named after gpt-oss (`gpt-oss-*`: strict structured
output, tools, streaming, no images); any other deployment is unknown. When capabilities alone empty the
chain, the call raises `UnsupportedCapabilityError`, a subclass of
`PolicyViolationError`, naming the missing capability per provider.

**Capability matrix** — what `llm_gateway/capabilities.py` currently asserts
for each provider's *known* model families (`✓` supported, `✗` known
unsupported, `?` unknown — treated as "don't skip" unless
`require_parameters` is set, see above). A cell reflects only what's been
verified against the vendor's docs, not a claim about every model that
provider might ever serve:

| Provider | Streaming | Tool calling | Structured output | Image input |
|---|---|---|---|---|
| `anthropic` (`claude-*`) | ✓ | ✓ | strict (`claude-haiku-4-5` and newer listed models), `?` otherwise | ✓ |
| `vertex` (same Claude family) | ✓ | ✓ | `✗` unless `VERTEX_STRUCTURED_OUTPUTS=true` (see [Claude on Google Vertex AI](#claude-on-google-vertex-ai-060)) | ✓ (base64 `data:` only — Vertex rejects URL image sources) |
| `openai` (`gpt-4o`/`gpt-4.1`/`gpt-5` families) | ✓ | ✓ | strict | ✓ |
| `openai` (other models, e.g. audio/realtime/older) | ✓ | `?` | `?` | `?` |
| `azure` (deployment named `gpt-oss-*`) | ✓ | ✓ | strict | `✗` |
| `azure` (any other deployment name) | `?` | `?` | `?` | `?` |
| `groq` (`openai/gpt-oss-20b`/`-120b`) | ✓ | ✓ | strict | `✗` |
| `groq` (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`) | ✓ | ✓ | JSON mode | `✗` |
| `groq` (other models) | ✓ | `?` | JSON mode | `?` |
| `mistral` | ✓ | ✓ | strict | `?` (Pixtral/multimodal models only, not asserted) |
| `openrouter` | ✓ | `?` | JSON mode + local validation (strictness depends on the upstream host) | `?` |
| `gemini` (`gemini-*`, with or without the `google/` prefix) | ✓ | ✓ | strict | ✓ |
| `huggingface` | ✓ | `?` | JSON mode + local validation (the model id is yours, so strictness is unknown) | `?` |
| `azure` (deployment named `llama-4-scout-*`) | `?` | `✗` | `✗` | ✓ |
| `openai_compat` | ✓ | `OPENAI_COMPAT_SUPPORTS_TOOLS` (default ✓) | strict if `OPENAI_COMPAT_STRICT_JSON_SCHEMA` else JSON mode | `?` |

"Strict" and "JSON mode" both serve `output_schema=`/`response_format`; only
strict mode gets constrained decoding from the provider itself — JSON mode
relies on the schema in the prompt plus the gateway's own validation
(structured.py), which is why `require_parameters` treats JSON-mode-only
models as not meeting a hard structured-output requirement. See
[Structured output: `output_schema=`](#structured-output-output_schema) for
per-provider request shapes.

#### Cost: `cost_usd`, `max_cost_usd`, budget hook, `sort`

- **`Completion.cost_usd`** is computed from the served call's actual usage:
  uncached input, cache reads, cache writes and output, each at its own
  rate. It is `None` when the model has no price, never a guessed `0`. It is
  excluded from `Completion` equality.
- **Prices** (USD per 1M tokens) live in `llm_gateway/pricing.py`, keyed
  `"provider/model"`. The defaults cover only the default models, at list
  price, checked 2026-09-14: `claude-haiku-4-5` ($1 input, $0.10 cache read,
  $1.25 cache write, $5 output), `gpt-4o-mini` ($0.15 / $0.075 cached /
  $0.60) and Groq's `openai/gpt-oss-120b` ($0.15 / $0.60). Azure deployments
  have no default (the price depends on the deployment's model and SKU), and
  neither does Groq's `llama-3.3-70b-versatile` ("Contact sales"): their
  cost is `None` until you set one. Add or replace entries with
  `MODEL_PRICES`, e.g.
  `{"azure/mistral-medium-3-5": {"input_per_mtok": ..., "output_per_mtok": ...}}`.
  Negotiated discounts, batch pricing and regional premiums are not applied.
- **`max_cost_usd`** skips providers whose *estimated worst case* exceeds the
  cap: prompt characters / 4 as input tokens, at the higher of the input and
  cache-write rates, plus the full `max_tokens` at the output rate. Output is
  the dominant term and is charged in full, so the estimate is conservative
  for text. Chars/4 can undercount non-English text and code, and image
  tokens aren't estimated. A provider whose model has no price is skipped,
  because the cap can't be checked.
- **`budget_check`** (`ProviderPolicy(budget_check=fn)`): the host app's
  hook, sync or async, called right before each provider attempt as
  `fn(provider, model, estimated_cost_usd)`. Return falsy to deny. A denial
  skips that provider like any other exclusion and **never counts toward
  its circuit breaker**. If every provider is denied, the call raises
  `PolicyViolationError`. An exception from the hook propagates. The library
  keeps no per-user state or spend ledger; the hook is where yours plugs in.
- **`sort="price"`** tries the cheapest estimated provider first (unpriced
  last, ties in `provider_order`). The default `order` keeps
  `provider_order`. There is no latency sort.

#### Errors and observability

`PolicyViolationError` (a subclass of `LLMError`, `ErrorKind.POLICY_VIOLATION`:
not retried, never counted by the breaker) names the effective policy and
each excluded provider with its reasons, in the message and as
`.exclusions`. It never includes prompt content. The same exclusions are
logged at DEBUG on the `llm_gateway` logger and recorded on the call's span
as `llm_gateway.policy`, `llm_gateway.policy.eligible_providers`,
`llm_gateway.policy.excluded_providers` and
`llm_gateway.policy.exclusion_reasons`. `complete_with_usage()` spans also
record `llm_gateway.cost_usd`.

#### Over HTTP

`POST /v1/chat/completions` accepts the same fields (minus `budget_check`)
as a `policy` object:

```json
{"messages": [...], "policy": {"residency": "eu", "require_dpa": true, "only": ["azure"]}}
```

It is merged with the server's `POLICY_*` settings under the same rules, so
a client can narrow the server policy but never loosen it. Unknown fields
are rejected with 422, an invalid provider id or residency with 400, and a
request no provider may serve with 400 (`invalid_request_error`) before any
provider is called. For `"stream": true` that last case is an SSE error
event with code 400.

#### Settings

| Variable | Default | Purpose |
|---|---|---|
| `PROVIDER_METADATA` | `{}` | JSON object: provider id → `region` / `retention` / `trains_on_data` / `dpa` / `notes`. Operator-asserted. |
| `POLICY_RESIDENCY` | — | Only providers whose `region` equals this, e.g. `eu`. |
| `POLICY_REQUIRE_ZERO_RETENTION` | `false` | Only `retention=zero`. |
| `POLICY_FORBID_TRAINING` | `false` | Only `trains_on_data=false`. |
| `POLICY_REQUIRE_DPA` | `false` | Only `dpa=true`. |
| `POLICY_ONLY` | — | Comma-separated provider ids allowed. |
| `POLICY_IGNORE` | — | Comma-separated provider ids never used. |
| `POLICY_REQUIRE_PARAMETERS` | `false` | Also skip models with unknown support for a requested feature, and JSON-mode-only models for `output_schema`. |
| `POLICY_MAX_COST_USD` | `0` | Cap on a call's estimated worst-case cost. `0` disables it. |
| `POLICY_SORT` | `order` | `order` or `price`. |
| `BLOCK_RETIRED_MODELS` / `RETIREMENT_WARNING_DAYS` | `true` / `90` | Skip providers whose model the vendor has retired (`ModelRetiredError` when none is left) and warn about models retiring within the window. See `llm_gateway/lifecycle.py` for the sources. |
| `MODEL_PRICES` | `{}` | JSON object: `"provider/model"` → `input_per_mtok`, `output_per_mtok`, optional `cached_input_per_mtok`, `cache_write_per_mtok`. Merged over the defaults. |

Not covered yet: `chat()` / `stream_chat()` results don't carry `cost_usd`;
`GET /v1/models` availability ignores the policy; the HTTP service has no
budget hook.

### EU residency (0.11.0)

**Claude 5.5 on the Vertex `eu` multi-region endpoint.** Claude Haiku 5.5, Sonnet
5.5 and Opus 5.5 are not served from single EU regions: use `global` or the
`eu`/`us` multi-region endpoints ([Claude on Vertex][vx-anthropic], checked
2026-10-19). `VERTEX_LOCATION=eu` sends requests to
`https://aiplatform.eu.rep.googleapis.com/v1` with the path
`/v1/projects/<project>/locations/eu/publishers/anthropic/models/<model>:rawPredict`
(`:streamRawPredict` when streaming). Model ids carry no `@date`:
`claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`.

```bash
VERTEX_PROJECT_ID=my-project
VERTEX_LOCATION=eu
VERTEX_MODEL=claude-haiku-5-5
```

The host is built by the library (`vertex.base_url()`), so any `anthropic[vertex]>=1.5`
works. 5.x request safety (no `temperature`/`top_p`, `ANTHROPIC_EFFORT`,
`ANTHROPIC_THINKING`) now applies to `vertex` too; before 0.11.0 only the
`anthropic` provider sent thinking/effort. Multi-region endpoints cost 10% more
than `global` (`VERTEX_REGIONAL_PREMIUM`).

**`residency` per provider.** Derived from configuration, never from the network:

| Provider | Residency |
| --- | --- |
| `vertex`, `gemini` | location: `eu` and `europe-*` -> `eu`; `us`, `us-*` -> `us`; `global` -> `global`; else `unknown` |
| `azure` | `AZURE_DATA_ZONE` (`eu`, `us`, `global`), else `AZURE_REGION` or an endpoint host label that is an EU region -> `eu`, else `unknown` |
| `mistral` | `eu` while the host is `api.mistral.ai` |
| `anthropic`, `openai`, `huggingface`, `openrouter` | `global` (may route anywhere) |
| `groq` | `us` |
| `openai_compat` | `unknown` |

```python
from llm_gateway import GatewayConfig, residency_report

residency_report(GatewayConfig())  # chain only: {"vertex": "eu", "anthropic": "global"}
residency_report(GatewayConfig(), all_providers=True)
```

**Strict mode.** `REQUIRE_RESIDENCY=eu` (`GatewayConfig.require_residency`, default
unset) makes routing refuse any provider whose residency is not `eu`, and an
`unknown` residency is never allowed. It applies to `complete`, `chat`,
`stream_chat`, `force_provider` and an edited `provider_order`, is checked per
call before any network request, and never falls through: if the EU providers
fail you get the usual `AllProvidersExhaustedError`, and if none is eligible you
get `ResidencyViolationError` (a `PolicyViolationError`; HTTP 400 on the
service). It is independent of `POLICY_RESIDENCY`, which compares operator
asserted `PROVIDER_METADATA`. Unset, behaviour is unchanged. Residency says where
the configuration sends prompts; it is not a vendor audit or a contract.

### OpenAI-compatible hosts: Mistral, OpenRouter, any (0.7.0)

Three more provider ids share one implementation (`providers/openai_compatible.py`)
for hosts that speak the OpenAI Chat Completions API at their own base URL:

| id | Host | Notes |
|---|---|---|
| `mistral` | `https://api.mistral.ai/v1` | Mistral AI, a French company with an EU-hosted API. Tools, streaming and strict `json_schema` output. |
| `openrouter` | `https://openrouter.ai/api/v1` | A US broker that forwards to many third-party hosts. `OPENROUTER_PROVIDER_ALLOW` pins the upstream hosts. Structured output uses JSON mode + local validation, since strictness depends on the upstream host. |
| `openai_compat` | `OPENAI_COMPAT_BASE_URL` | Whatever you point it at. Declare what it supports with `OPENAI_COMPAT_SUPPORTS_TOOLS` / `OPENAI_COMPAT_STRICT_JSON_SCHEMA`. |

Add them to `PROVIDER_ORDER` like any other id; the breaker, retries, failover,
policies and the price table treat them the same way. The library asserts no
residency, retention or training facts for any of them: a `residency=eu` policy
excludes `mistral` until your `PROVIDER_METADATA` says `{"mistral": {"region": "eu"}}`,
and `openrouter` is only as EU as the hosts you pin. Default prices cover
`mistral/mistral-small-latest` and `openrouter/openai/gpt-oss-120b`; set
`MODEL_PRICES` for anything else (an `openai_compat` model has no default).

### Gemini, Llama and Hugging Face (0.9.0)

Three more model families, all **off by default**: with none of the settings
below, an existing deployment behaves exactly as before. The library asserts no
residency, retention, training or DPA fact for any of them; those stay in your
`PROVIDER_METADATA`, and a provider with no entry there fails every
compliance requirement of a policy (see
[Provider policy](#provider-policy-and-cost-controls-050)).

#### Gemini on Vertex AI (`gemini`)

Vertex AI's [OpenAI-compatible endpoint][vx-openai] (`.../projects/<project>/locations/<location>/endpoints/openapi`),
through the shared OpenAI-compatible request code: Chat Completions, streaming,
tool calling, image input and strict `json_schema` output. Model ids look like
`google/gemini-3.5-flash`.

```bash
pip install "llm-gateway[vertex] @ git+https://github.com/AdamczykMaciej/llm-gateway.git"
```

```python
from llm_gateway import GatewayConfig

config = GatewayConfig(
    gemini_project_id="my-gcp-project",
    gemini_location="eu",
    gemini_model="google/gemini-3.5-flash",
    provider_order="anthropic,gemini,groq",
)
```

| Setting (env var = upper case) | Default | |
|---|---|---|
| `gemini_project_id` | — | Google Cloud project. **Switches the provider on.** It does not fall back to `vertex_project_id`, so an existing `vertex` setup never enables Gemini by accident. |
| `gemini_location` | `eu` | `global`, `eu`/`us` multi-region, or a region such as `europe-west3`. |
| `gemini_model` | `google/gemini-3.5-flash` | The Vertex model id, sent as `model`. |

**Credentials are the `vertex` provider's**, unchanged: Application Default
Credentials, `VERTEX_CREDENTIALS_FILE` (Workload Identity Federation),
`VERTEX_AZURE_APP_ID_URI`, `VERTEX_IMPERSONATE_SERVICE_ACCOUNT`; service-account
key files are refused. Google access tokens last one hour, so the token is not
baked into the cached client: the SDK awaits a token callback before every
request, which returns the current token and refreshes it in a worker thread
once google-auth says it has expired. The caller needs the *Vertex AI User* role
(Agent Platform User). Needs the existing `[vertex]` extra (and `[azure]` for
the Azure supplier); no new extra. A missing extra or any google-auth failure is
an auth error: the chain moves on and the breaker counts it.

**Locations per model** (Google's docs, checked 2026-09-29; verify before relying
on them, they change):

- **Gemini 3.5 Flash**: `eu` multi-region, plus `europe-west2` and `europe-west3`.
- **Gemini 3.8 Flash, 3.5 Flash-Lite, 3.1 Flash-Lite**: the `eu` multi-region.
- **Gemini 2.5 Flash / 2.5 Pro** retire on Vertex on 2026-10-20; don't start on them.

The library does not hardcode which model is served where: an unsupported
model/location pair is a 4xx from Google, which fails over without tripping the
breaker. **Not verified:** Google's OpenAI-compatibility page only shows the
global host (`aiplatform.googleapis.com`). The library builds the multi-region
host (`aiplatform.eu.rep.googleapis.com`) and regional hosts
(`<region>-aiplatform.googleapis.com`) the same way `vertex` does, but we could
not confirm that the `openapi` path is served on the `eu.rep` host. Test your
location before relying on it. Data-residency wording ("EU processing" versus
in-country) is the same as for Claude; see
[EU endpoints](#eu-endpoints-what-is-actually-guaranteed).

There are **no default prices** for Gemini: a call has `cost_usd=None` until you
set `MODEL_PRICES='{"gemini/google/gemini-3.5-flash": {...}}'`.

#### Llama: through Azure, no new code path

Llama is served by the `azure` provider you already have, so there is no `llama`
provider id. Deploy the model in Azure AI Foundry and point `AZURE_MODEL` at the
deployment. Facts from Azure's model catalog (checked 2026-09-29):
`Llama-4-Scout-17B-16E-Instruct` is available as **Global Standard only**, i.e.
processed in any Azure region, so it is **not EU-resident**; it lists **no tool
calling** and a text response format.

```bash
AZURE_ENDPOINT=https://my-resource.services.ai.azure.com
AZURE_MODEL=llama-4-scout-17b-16e-instruct   # your deployment name
AZURE_AUTH=entra
AZURE_REASONING_EFFORT=""      # Llama is not a reasoning model; omit the parameter
AZURE_MAX_TOKENS_PARAM=max_tokens
```

Capabilities are inferred from the deployment name, so name it after the model
(`llama-4-scout-*`): the gateway then knows it cannot do tools or structured
output, and a call that needs them skips it instead of failing. Any other
deployment name has unknown capabilities. **Not verified:** the exact
`reasoning_effort` and `max_tokens` behaviour of the `/openai/v1` route for a
Llama deployment; the settings above are the safe ones.

**Not implemented, on purpose:**
- *Llama on Vertex AI (Model-as-a-Service).* Google serves Llama 4 Maverick and
  Scout only from `us-east5` and Llama 3.3 70B from `us-central1` (the latter is
  deprecated, retirement 2026-10-21). There is no EU location, so it would not
  serve the residency need behind this work.
- *Meta's own hosted API.* Not a hyperscaler managed endpoint.

#### Hugging Face (`huggingface`)

Two ways to use one provider id, both OpenAI-compatible with a Bearer token:

| Target | `HUGGINGFACE_BASE_URL` | Use |
|---|---|---|
| Inference Providers **router** | `https://router.huggingface.co/v1` (default) | Convenience. |
| A **dedicated Inference Endpoint** | `https://<id>.<region>.<cloud>.endpoints.huggingface.cloud/v1` | The option you can control for GDPR: you pick the region and cloud. |

> **GDPR warning.** The router is a broker: it **forwards your prompts to
> third-party inference providers** chosen per request (model suffixes such as
> `:fastest`, `:cheapest`, `:preferred` or `:<provider>` steer that choice). You
> cannot state a residency, retention or training position for the router as a
> whole. If those matter, use a **dedicated Inference Endpoint** in an EU region
> and record it in `PROVIDER_METADATA`.

| Setting (env var = upper case) | Default | |
|---|---|---|
| `huggingface_api_key` | — | Token. Read from `HUGGINGFACE_API_KEY` or `HF_TOKEN`. |
| `huggingface_model` | — | **Required; no default.** The model id is yours (`openai/gpt-oss-120b:cheapest`, or whatever the endpoint serves), so the provider is unconfigured until it is set. |
| `huggingface_base_url` | `https://router.huggingface.co/v1` | Must be `http(s)://`; a trailing slash is removed. |

Because the model is operator-chosen, tool support and image input are unknown
(`?`); streaming and JSON-mode structured output (schema in the prompt, output
validated locally) are used. With `require_parameters` a call that needs tools is
skipped for this provider. There are no default prices: set `MODEL_PRICES` or
`cost_usd` is `None`.

### When no provider can serve the call (0.8.0)

`complete()` / `complete_with_usage()` / `chat()` / `stream_chat()` raise
`LLMError` when nothing could serve a call, same as always — but now one of
two `LLMError` subclasses, so a caller can tell them apart without parsing
the message:

- **`GatewayNotConfiguredError`**: not one provider in `provider_order` has
  credentials set. A deployment problem — the message names which env vars
  to set.
- **`AllProvidersExhaustedError`**: at least one provider is configured, but
  the call still couldn't be served: every attempt failed (e.g. an Anthropic
  spend limit, an OpenAI billing lapse and a Groq rate limit, all at the same
  time), or every configured provider's circuit breaker is already open (or
  the call deadline ran out before any attempt). This is the transient case —
  the same providers are expected to recover within
  `BREAKER_COOLDOWN_SECONDS`, so it's reasonable for the caller to retry
  after a short wait rather than treat it as a configuration error.

Both existed as plain `LLMError` before 0.8.0 with the same messages; this
is purely additive (new, more specific exception types), so `except
LLMError` code keeps working unchanged. Catch the subclasses first if you
want to react differently:

```python
from llm_gateway import (
    AllProvidersExhaustedError,
    GatewayNotConfiguredError,
    LLMError,
    complete,
)

try:
    text = await complete(system=system, prompt=prompt, config=config)
except GatewayNotConfiguredError:
    ...  # alert: missing configuration, not a runtime incident
except AllProvidersExhaustedError:
    ...  # back off and retry, or serve a "try again shortly" response
except LLMError:
    ...  # PolicyViolationError, LLMDeadlineExceeded, or any other LLMError
```

## 2. As an HTTP service (OpenAI-compatible)

```bash
pip install "llm-gateway[service] @ git+https://github.com/AdamczykMaciej/llm-gateway.git"
llm-gateway   # serves on :8080
```

or with Docker: `docker build -t llm-gateway . && docker run -p 8080:8080 --env-file .env llm-gateway`.

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hi!"}]}'
```

Response is OpenAI-shaped, so any OpenAI-SDK-compatible client works by just
changing `base_url`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key=GATEWAY_API_KEY)
client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Hi!"}])
```

`model`:
- `"auto"` (default) — runs the configured provider fallback chain.
- `"<provider>/<model>"`, e.g. `"anthropic/claude-sonnet-4-6"` or
  `"openrouter/openai/gpt-oss-120b"` — calls that provider directly, no
  fallback. Any registered provider id works (`anthropic`, `azure`, `groq`,
  `openai`, `vertex`, `gemini`, `mistral`, `openrouter`, `openai_compat`,
  `huggingface`); a request
  for anything else gets a 400.

Endpoints: `POST /v1/chat/completions`, `GET /v1/models`, `GET /v1/usage` (all
bearer-key auth when `GATEWAY_API_KEYS` is set); `GET /health` (no auth, always).
Note: `/healthz` is deliberately not used — it's reserved platform-wide on
Cloud Run and 404s for external callers regardless of app routing.

### Tool calling / ReAct-style agents

`tools`/`tool_choice`/`tool_calls` follow OpenAI's wire format exactly, so
LangGraph's prebuilt `create_react_agent` (or any LangChain `ChatOpenAI`
consumer) works with zero custom integration code — just point `base_url`
at the gateway. See `examples/langgraph_react_agent.py` for a full working
example (weather-lookup tool, real multi-turn tool-call round trip).

Anthropic has no native tool format compatible with OpenAI's — the gateway
translates both directions internally (`providers/_anthropic_translate.py`),
so tool-calling works identically regardless of which provider actually
serves the request. `tool_choice: "none"` is enforced by omitting tools
from that call entirely (Anthropic has no direct equivalent otherwise).

**One tool call per turn (0.16.0).** `chat(..., parallel_tool_calls=False)`
(also `stream_chat`) asks the model for at most one tool call per turn:
OpenAI, Azure, Groq, Mistral and OpenRouter get `parallel_tool_calls: false`,
Anthropic and Vertex Claude get `disable_parallel_tool_use` on `tool_choice`
(`{"type": "auto"}` is added when you gave none; `tool_choice="none"` is
untouched). Gemini's OpenAI-compatible endpoint, Hugging Face and a generic
`openai_compat` host have no documented switch, so nothing is sent: the call
works but may still return several tool calls, so keep handling a list.
`llm_gateway.providers.PARALLEL_TOOL_CALLS_SUPPORTED` says which is which.
Leaving it unset (`None`, the default) sends nothing.

| Provider | `parallel_tool_calls=False` honoured | Sent as |
|---|---|---|
| `openai`, `azure`, `groq`, `mistral`, `openrouter` | yes | `parallel_tool_calls: false` |
| `anthropic`, `vertex` (Claude) | yes | `disable_parallel_tool_use: true` on `tool_choice` |
| `gemini`, `huggingface`, `openai_compat` | no (ignored) | nothing |

<!-- example: parallel_tool_calls -->
```python
from llm_gateway import chat
from llm_gateway.providers import PARALLEL_TOOL_CALLS_SUPPORTED

result = await chat(
    messages=[{"role": "user", "content": "Weather in Warsaw and Paris?"}],
    tools=[weather_tool],
    parallel_tool_calls=False,
)
for call in result.tool_calls:  # still a list: handle one or many
    ...
honoured = PARALLEL_TOOL_CALLS_SUPPORTED["openai"]  # True
```

**Tool result size guard (0.16.0).** `TOOL_RESULT_MAX_CHARS` (default `0`,
off) or `chat(..., max_tool_result_chars=N)` cuts any `role: "tool"` message
longer than N characters (text parts included) to N characters plus a marker
stating how much was omitted, so one giant tool output is not resent on every
turn. Your own message list is not modified.

<!-- example: tool_result_cap -->
```python
from llm_gateway import chat

result = await chat(
    messages=[
        {"role": "user", "content": "Summarise the file."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": huge_file_text},
    ],
    tools=[read_file_tool],
    max_tool_result_chars=20_000,  # 0 disables; None uses TOOL_RESULT_MAX_CHARS
)
```

The cap counts characters, not tokens, and only touches `role: "tool"` messages
(system, user and assistant text are never cut). A negative or non-integer
value raises `InvalidRequestError`.

### Structured output

`response_format` (`{"type": "json_schema", "json_schema": {...}}` or
`{"type": "json_object"}`) is passed straight through for OpenAI/Groq —
they support it natively. Anthropic has no equivalent feature, so it's
emulated with a forced single tool call matching the schema, transparently
unwrapped back into plain `content` — the caller never sees a tool call,
just the same JSON-schema response shape as any other provider.

In-process callers who want validated output with failover should use
`complete_with_usage(output_schema=...)` instead (see "Structured output"
under the library section), which uses Anthropic's native structured outputs.

### Sampling parameters

`temperature`, `top_p`, `stop`, `seed`, `presence_penalty`, `frequency_penalty`
are accepted and passed through to whichever provider serves the request.
Groq/OpenAI accept all of them natively; Anthropic supports `temperature`,
`top_p`, and `stop` (translated to `stop_sequences`) — `seed` and the two
penalty params have no Anthropic equivalent and are silently dropped rather
than erroring. For Claude 5.x models (and Opus 4.7/4.8), which return a 400 for
non-default `temperature`/`top_p`/`top_k`, the gateway drops `temperature` and
`top_p` before the request; `stop` still passes.

### Errors

Error responses are OpenAI-shaped (`{"error": {"message", "type", "code"}}`),
not FastAPI's default `{"detail": "..."}` — so the openai-python SDK (and
therefore LangChain) can parse them the way it expects to.

### Retries, failover and timeouts

Every provider failure is classified once, in `llm_gateway/errors.py`, from
the anthropic/openai SDK exception hierarchies (Groq goes through the openai
SDK). The classification decides three things: whether the same provider is
retried, whether the error counts toward that provider's circuit breaker,
and — always — failing over to the next provider in `PROVIDER_ORDER`.

| Kind | Errors | Retry same provider | Counts for breaker | Fails over |
|---|---|---|---|---|
| Transient | connection errors, 408, 409, 5xx, Anthropic 529 `overloaded` | yes | yes | yes |
| Timeout | SDK `APITimeoutError`, gateway per-attempt timeout | no | yes | yes |
| Rate limited | 429 | no | yes | yes |
| Auth | 401, 403; `ProviderAuthError` (e.g. no Entra token for Azure) | no | yes | yes |
| Billing | 400/402/429 whose message says the account is out of credit, over a spend limit or out of quota (Anthropic "credit balance is too low" / "reached your specified API usage limits", OpenAI `insufficient_quota`); matched case-insensitively on stable markers | no | yes, and one occurrence opens the breaker for `BREAKER_COOLDOWN_SECONDS` | yes |
| Invalid request | 400 (including Azure's `content_filter`), 404, 413, 422, any other 4xx | no | **no** | yes |
| Unknown | anything else (e.g. a response-parsing bug) | no | yes | yes |

Errors that arrive *inside* an already-open SSE stream carry no useful HTTP
status; they are classified by their `error.type` (`overloaded_error`,
`invalid_request_error`, ...).

Why these choices:

- **Only transient errors are retried** (`RETRY_ATTEMPTS`, default `2` =
  one retry, after `RETRY_BASE_DELAY_SECONDS`, default `0.2`s, doubling).
  An auth failure or a malformed request fails identically on the next try.
- **Timeouts and 429s fail over immediately.** Retrying a hung provider
  spends a whole second timeout the next provider could use; retrying a
  throttled provider 0.2 s later almost always gets another 429. (The
  gateway has no provider-side rate-limit handling beyond this — the
  `RATE_LIMIT_PER_MINUTE` limiter only applies to inbound callers.)
- **Auth errors fail over and count for the breaker**, so one provider's
  revoked key doesn't take down the chain, and a persistently broken key is
  skipped for `BREAKER_COOLDOWN_SECONDS` instead of costing a call every time.
- **Invalid-request errors still fail over, but never trip the breaker.**
  The gateway translates each request per provider (sampling params, image
  blocks, tools, structured output) and providers differ in context window,
  model names and content policy, so "rejected here" doesn't reliably mean
  "rejected everywhere". The extra call is cheap: 4xx responses are fast and
  never retried. It must not count for the breaker, though — a caller's bad
  request says nothing about the provider's health, and counting it would
  let one caller take a healthy provider out of rotation for everyone.
- **The SDKs' own retries are off** (`SDK_MAX_RETRIES=0`). The gateway owns
  retries now; SDK retries (default 2) multiplied every gateway attempt — up
  to 6 HTTP requests per provider — retried 429s blindly, slept on
  `retry-after` instead of failing over, and were invisible to tracing and
  the breaker.

Streaming uses the same rules for its pre-flight (everything before the
first chunk reaches the caller, including a retry); after that, a failure
ends the stream — see [Streaming](#streaming).

**Time bounds** (`0` disables any of them):

| Setting | Default | Bounds |
|---|---|---|
| `REQUEST_TIMEOUT_SECONDS` | `45` | One non-streaming attempt on one provider. Passed to the SDK client (5 s connect) and enforced by the gateway around the whole attempt. |
| `STREAM_IDLE_TIMEOUT_SECONDS` | `30` | Streaming: the wait for the response to start and every gap between chunks (SDK read timeout). Not a cap on a stream that keeps flowing. |
| `FIRST_TOKEN_TIMEOUT_SECONDS` | unset | `stream_chat()` only: fail over when no first chunk arrives within this many seconds. Unset = no extra bound. See "Per-attempt usage hook and first-token timeout". |
| `STREAM_MAX_RESTARTS` | `1` | Mid-stream restarts one `stream_chat()` call may make (see `STREAM_RESTART_ON_FAILURE`) |
| `CALL_DEADLINE_SECONDS` | `90` | One whole `complete()`/`chat()`/`stream_chat()` call — every attempt, retry, backoff and failover, including a stream that has already started. |

When the deadline runs out the call raises `LLMDeadlineExceeded`, a subclass
of `LLMError`, so existing `except LLMError` handling (and the HTTP service's
503 / SSE error event) needs no change. A timeout that fired only because
the deadline ran out isn't counted against that provider's breaker.

The defaults are sized for single completions of up to ~2000 output tokens,
which usually finish in a few seconds and occasionally take ~30 s: 45 s
gives that 50% headroom, and 90 s fits one hung provider plus a full attempt
on the next. Raise both for long generations (large `max_tokens` on a slow
model, or long streams).

Worst case for one call with the default three-provider chain:

| | Before (0.2.0) | After (0.3.0) |
|---|---|---|
| Non-streaming | 2 gateway × 3 SDK attempts × 600 s timeout per provider, plus backoff: ~1 h per provider, ~3 h for the chain — and no bound at all for a provider that trickles bytes | 90 s |
| Streaming | 3 SDK attempts × 600 s to open, per provider (~90 min for the chain); no bound once the stream started | 90 s, start to last chunk |

## Observability

Spans follow the OpenTelemetry GenAI conventions (Development status; they now live in
github.com/open-telemetry/semantic-conventions-genai, which could not be fetched in detail when
this was written, so only well-established attributes were added). Per call span:
`gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`,
`gen_ai.request.max_tokens`, `gen_ai.response.model`, `gen_ai.response.finish_reasons`,
`gen_ai.usage.*_tokens` and `error.type`. Each provider attempt is a child `llm_gateway.attempt`
span with the same keys. Deprecated aliases (`gen_ai.system`, `llm_gateway.*`) remain. Span names keep
the `llm_gateway.*` form. Prompt text is off unless `TRACE_INCLUDE_PROMPTS=true` (PII-masked,
truncated); responses are never recorded. Attribute values are bounded (ids, classes, counts).

## Error reference

Everything is importable from `llm_gateway`. "Retried" means the gateway
retries the same provider (`RETRY_ATTEMPTS`); every provider failure then
fails over to the next provider. "Caller should retry" is about the exception
you finally see.

| Error | Raised when | Retried by the gateway? | Fails over? | Caller should retry? |
|---|---|---|---|---|
| `LLMError` | Base class: no provider could serve the call | n/a | n/a | see the subclass |
| `GatewayNotConfiguredError` | No provider in `provider_order` has credentials/config | no | n/a (nothing to try) | no, fix configuration |
| `AllProvidersExhaustedError` | Providers are configured, but every attempt failed or every breaker is open | after the provider failures below | n/a (chain spent) | yes, after about `BREAKER_COOLDOWN_SECONDS` |
| `LLMDeadlineExceeded` | `CALL_DEADLINE_SECONDS` ran out across retries and failovers | no | no (stops the chain) | yes, possibly with a higher deadline |
| `PolicyViolationError` | The routing policy excludes every provider (residency, retention, DPA, cost cap, ...) | no | n/a (raised before any attempt) | no, change the policy or request |
| `ResidencyViolationError` | `REQUIRE_RESIDENCY` is set and no provider matches (subclass of `PolicyViolationError`) | no | n/a | no |
| `ModelRetiredError` | Providers were excluded only because their model is retired (announced shutdown date reached; `lifecycle.py`). Subclass of `PolicyViolationError` | no | n/a | no, change the model or set `BLOCK_RETIRED_MODELS=false` |
| `UnsupportedCapabilityError` | Providers were excluded only because their model can't do a feature the request uses (subclass of `PolicyViolationError`) | no | n/a | no, drop the feature |
| `InvalidRequestError` | The request is malformed (bad tool definition, schema, `tool_choice`, tool-result pairing); also a `ValueError`; HTTP 400 | no | n/a (raised before any attempt) | no, fix the request |
| `PrivacyPolicyMissingError` | A `PrivacyLayer(strict=True)` call had no `privacy=` policy; a `RuntimeError`, raised before anything is sent | no | n/a | no, pass a policy |
| `InvalidOutputError` | A provider answered with unusable output (refusal, invalid JSON, schema failure). Fails over; surfaces only inside `LLMError` | no | yes | rarely; a different prompt or schema |
| `ToolCallInvalidError` | `chat(validate_tool_calls="error")` and the reply named a tool the request never offered, failed the tool's JSON Schema, or exceeded `stream_max_tool_arguments_chars` (subclass of `InvalidOutputError`; `issues` hold call id, tool, kind, paths, never values; fails over) | no | yes | rarely; the model usually corrects itself with `tool_error_message` |
| `ToolCallTruncatedError` | The reply hit `max_tokens` inside a tool call (subclass of `InvalidOutputError`; fails over the same way) | no | yes | yes, with a larger `max_tokens` |
| `OutputTruncatedError` | A structured-output reply hit `max_tokens` and is not complete JSON (subclass of `InvalidOutputError`; fails over; never repaired by a paid retry) | no | yes | yes, with a larger `max_tokens` |
| `StreamTooLargeError` | A streamed reply passed `stream_max_tool_arguments_chars` or `stream_max_total_chars` (subclass of `InvalidOutputError`; fails over the same way) | no | yes (not by mid-stream restart) | no |
| `ResponseTooLargeError` | An HTTP response passed `max_response_body_bytes`, `max_sse_event_bytes` or `max_stream_bytes` (subclass of `StreamTooLargeError`; classified invalid output, no breaker count, fails over) | no | yes (not by mid-stream restart) | no |
| `FirstTokenTimeoutError` | A streaming attempt sent no first chunk within `first_token_timeout_seconds` (subclass of the builtin `TimeoutError`: a provider timeout, fails over before anything is yielded) | no | yes | yes |
| `EmptyCompletionError` | A provider returned no text and no tool calls (often a reasoning model out of budget). Fails over | no | yes | raise `max_tokens` |
| `ProviderAuthError` | A provider could not authenticate before sending (e.g. no Entra token). Fails over | no | yes | no, fix credentials |

Provider failures are classified once (`errors.classify`):

| Kind | Examples | Retried | Breaker |
|---|---|---|---|
| `TRANSIENT` | connection error, 408, 409, 5xx, Anthropic 529 | yes | counts |
| `TIMEOUT`, `RATE_LIMITED` | per-attempt timeout; 429 | no | counts |
| `AUTH` | 401, 403 | no | counts |
| `BILLING` | out of credit or over a spend limit | no | opens at once |
| `INVALID_REQUEST`, `INVALID_OUTPUT` | other 4xx; unusable output | no | ignored |
| `EMPTY_RESPONSE`, `UNKNOWN` | no usable text; anything else | no | counts |
| `POLICY_VIOLATION` | `PolicyViolationError`: the routing policy excluded every provider (raised before any call) | no | ignored |

Messages never contain prompt content, model output or credentials.

## Public API reference

Every name in `llm_gateway.__all__` is documented in this README. The ones not described
elsewhere:

| Name | What it is |
|---|---|
| `ProviderFailure` | One failed attempt in `AllProvidersExhaustedError.failures`: `provider`, `model`, `kind`, `status_code`, `detail` (credential-scrubbed, capped at 300 characters) |
| `FailureClass` | `Literal` of the closed set of `failure_class()` labels, the type of `ProviderFailure.kind` (`network`, `timeout`, `rate_limited`, `auth`, `billing`, `invalid_request`, `invalid_output`, `empty_response`, `policy_violation`, `model_retired`, `overloaded`, `unknown`) |
| `LongContextTier` | A `ModelPrice` tier: rates for requests whose input exceeds a token threshold; the whole request is billed at the tier rates |
| `RoutableModel` | One `provider/model` pair a call may reach, with its worst-case cost (`None` if unpriced); see `routable_models()` and `estimate_max_cost()` |
| `BudgetCheck` | The `ProviderPolicy(budget_check=...)` hook protocol: called before each attempt with provider, model and estimated worst-case cost; return falsy to skip that provider |
| `AttemptHook` | The `on_attempt` callback type: a sync or async callable taking an `AttemptReport` |
| `TaskProfile`, `TaskRegistry`, `RoutingDecision`, `CandidateReport`, `ShadowResult` | Task router types (see "Task-aware router"); `Candidate`, `Signal` and `route()` live in `llm_gateway.task_router` |
| `QualityTable`, `QualityEntry`, `LatencyBook` | The router's quality and latency data |
| `InMemoryLearner`, `OutcomeRecorder` | Opt-in learning hook (off by default) and its interface |
| `resolve_chain()`, `shadow_route()` | Routed provider order (raises `PolicyViolationError` if every candidate is filtered) and shadow mode |
| `ToolCall` | A tool call in a `ChatResult` / `StreamDelta`: `id`, `name`, parsed `arguments` |
| `ToolCallIssue` | One problem `check_tool_calls()` found (`kind`, tool, argument paths, never values) |
| `ApprovalDenied` | A call `gate_tool_calls()` refused; `message()` is a `role: "tool"` message to feed back |
| `UntrustedContent` | The fenced block `wrap_untrusted()` returns; `str()` is prompt-ready |
| `Provenance`, `provenance_of()` | AI-output provenance record and its builder (see "AI-output provenance") |
| `Marker`, `Signer`, `NoopMarker`, `AppendMarker` | Media-marking contract the app implements, the app-owned signer, a dev no-op marker and a reference (non-C2PA) marker |
| `TRAINED_ALGORITHMIC_MEDIA` | The IPTC digital-source-type URI used in the assertion |
| `circuit_breaker_status()` | Per-provider breaker state (`open` / `half_open` / `closed`) for a health endpoint |
| `reset_circuit_breakers()` | Close every breaker again; for tests |
| `Message`, `SystemMessage`, `UserMessage`, `AssistantMessage`, `ToolMessage` | Typed message shapes for `chat()` / `stream_chat()`. Typing only: plain dicts are still accepted |
| `ContentPart`, `TextPart`, `ImagePart`, `ImageUrl` | Typed content parts of a message (text and image) |
| `ToolSpec`, `FunctionSpec` | The `tools=[...]` entry and its `function` object |
| `ToolChoice`, `NamedToolChoice`, `NamedFunction` | The `tool_choice` argument: `"auto"`, `"none"`, `"required"` or a named function |
| `ToolCallMessagePart`, `FunctionCall` | A tool call as it appears inside an assistant message |

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Primary provider |
| `GROQ_API_KEY` | — | Fallback provider (free tier available) |
| `OPENAI_API_KEY` | — | Fallback provider |
| `AZURE_ENDPOINT` | — | Azure AI Foundry / Azure OpenAI resource endpoint; see [Azure AI Foundry](#azure-ai-foundry-042) |
| `AZURE_MODEL` | — | Azure deployment name |
| `AZURE_AUTH` | `entra` | `entra` (needs the `[azure]` extra) or `api_key` |
| `AZURE_API_KEY` | — | Azure resource key, for `AZURE_AUTH=api_key` |
| `AZURE_MANAGED_IDENTITY_CLIENT_ID` | — | User-assigned managed identity for Entra auth; unset uses `DefaultAzureCredential` |
| `AZURE_REASONING_EFFORT` | `low` | `reasoning_effort` on every azure request; `""` omits it |
| `AZURE_MAX_TOKENS_PARAM` | `max_completion_tokens` | Token-budget field for azure requests: `max_completion_tokens` or `max_tokens` |
| `VERTEX_PROJECT_ID` | — | Google Cloud project for Claude on Vertex AI; see [Claude on Google Vertex AI](#claude-on-google-vertex-ai-060). Needs the `[vertex]` extra |
| `VERTEX_LOCATION` | `europe-west1` | `global`, `eu`/`us` multi-region, or a region. Claude 5.5 needs `global` or `eu`/`us` |
| `REQUIRE_RESIDENCY` | — | e.g. `eu`: refuse providers whose residency differs; see [EU residency](#eu-residency-0110) |
| `AZURE_DATA_ZONE` / `AZURE_REGION` | — | Where the azure deployment processes prompts (`eu`/`us`/`global`; an EU region name) |
| `VERTEX_MODEL` | `claude-haiku-4-5@20251001` | Vertex model id |
| `VERTEX_CREDENTIALS_FILE` | — | Credential configuration file (e.g. Workload Identity Federation `external_account`); unset uses ADC. Key files are rejected |
| `VERTEX_IMPERSONATE_SERVICE_ACCOUNT` | — | Service account email to impersonate |
| `VERTEX_AZURE_APP_ID_URI` | — | WIF from an Azure managed identity: the Entra application ID URI (needs the `[azure]` extra) |
| `VERTEX_AZURE_MANAGED_IDENTITY_CLIENT_ID` | — | User-assigned managed identity for `VERTEX_AZURE_APP_ID_URI`; unset uses the system-assigned identity |
| `VERTEX_STRUCTURED_OUTPUTS` | `false` | Route `output_schema` calls to Vertex. Enable only after `constraints/vertexai.allowedPartnerModelFeatures` allows `publishers/anthropic/models/claude-haiku-4-5:structured_outputs` |
| `MISTRAL_API_KEY` | — | Mistral AI (EU company, EU-hosted API); see [OpenAI-compatible hosts](#openai-compatible-hosts-mistral-openrouter-any-070) |
| `MISTRAL_MODEL` | `mistral-small-latest` | |
| `OPENROUTER_API_KEY` | — | OpenRouter, a broker that forwards to third-party hosts |
| `OPENROUTER_MODEL` | `openai/gpt-oss-120b` | OpenRouter ids are `<vendor>/<model>` |
| `OPENROUTER_PROVIDER_ALLOW` | — | Comma-separated upstream hosts to pin routing to; requests fail rather than route elsewhere |
| `OPENROUTER_APP_URL` / `OPENROUTER_APP_NAME` | — | Sent as `HTTP-Referer` / `X-Title` (OpenRouter app attribution) |
| `OPENAI_COMPAT_BASE_URL` | — | Any host speaking the Chat Completions API (DeepSeek, Together, Fireworks, a local vLLM…). Registers provider id `openai_compat` |
| `OPENAI_COMPAT_API_KEY` | — | Its key; a keyless local server takes any non-empty value |
| `OPENAI_COMPAT_MODEL` | — | Its model id |
| `OPENAI_COMPAT_SUPPORTS_TOOLS` | `true` | Whether that host takes `tools` |
| `OPENAI_COMPAT_STRICT_JSON_SCHEMA` | `false` | Whether it enforces `json_schema`; otherwise JSON mode with the schema in the prompt |
| `GEMINI_PROJECT_ID` | — | Google Cloud project; switches on Gemini on Vertex AI; see [Gemini, Llama and Hugging Face](#gemini-llama-and-hugging-face-090). Reuses the `VERTEX_*` credential settings; needs the `[vertex]` extra |
| `GEMINI_LOCATION` | `eu` | `global`, `eu`/`us` multi-region, or a region |
| `GEMINI_MODEL` | `google/gemini-3.5-flash` | Vertex model id (OpenAI-compatible endpoint) |
| `HUGGINGFACE_API_KEY` / `HF_TOKEN` | — | Hugging Face token. The default router forwards to third parties; see the GDPR warning |
| `HUGGINGFACE_MODEL` | — | Required to enable Hugging Face; operator-chosen, no default |
| `HUGGINGFACE_BASE_URL` | `https://router.huggingface.co/v1` | Or a dedicated EU Inference Endpoint's `/v1` URL |
| `CLAUDE_MODEL` | `claude-haiku-4-5-20251001` | |
| `CLAUDE_MODEL_FALLBACK` | — | Retried once (same provider, before the chain moves on) when `CLAUDE_MODEL` is rejected: 404, or a 400 about the model or an unsupported parameter. Not used when a call names its own model |
| `ANTHROPIC_THINKING` | — | Claude 5.x only. `disabled` (Haiku 5.5 only; not sent with effort `xhigh`/`max`) or `adaptive`. Empty = the model default; Haiku 5.5 thinks by default and bills thinking as output |
| `ANTHROPIC_EFFORT` | — | Claude 5.x only. `low` \| `medium` \| `high` \| `xhigh` \| `max`, sent as `output_config.effort`. Haiku 5.5 defaults to `medium` |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq retired `llama-3.3-70b-versatile` on 2026-08-16 |
| `OPENAI_MODEL` | `gpt-4o-mini` | |
| `PROVIDER_ORDER` | `anthropic,groq,openai` | Comma-separated, tried in order |
| `BREAKER_FAILURE_THRESHOLD` | `3` | Consecutive failures before a provider is skipped |
| `BREAKER_COOLDOWN_SECONDS` | `60` | How long a tripped provider is skipped |
| `BREAKER_BILLING_COOLDOWN_SECONDS` | `300` | Cooldown after a billing/balance failure (a retry cannot fix it). `0` = use `BREAKER_COOLDOWN_SECONDS` |
| `BREAKER_MODEL_MISSING_COOLDOWN_SECONDS` | `1800` | Cooldown for one model after "model not found" or a retired model. `0` = use `BREAKER_COOLDOWN_SECONDS` |
| `RETRY_ATTEMPTS` | `2` | Total attempts on one provider for transient errors before failing over. `1` disables retries. |
| `MAX_ATTEMPTS_PER_CALL` | `0` | Hard cap on provider requests for one logical call, across every retry, failover and `repair_attempts` call. `0` = no cap. |
| `BREAKER_COUNT_RETRIES` | `false` | `true`: every retried failure also counts toward `BREAKER_FAILURE_THRESHOLD`, so concurrent callers open the breaker sooner and stop retrying a provider others just tripped. |
| `RETRY_BASE_DELAY_SECONDS` | `0.2` | Delay before a retry; doubles each attempt. |
| `REQUEST_TIMEOUT_SECONDS` | `45` | Per-attempt timeout for non-streaming calls. `0` falls back to the SDK default (600 s). |
| `STREAM_IDLE_TIMEOUT_SECONDS` | `30` | Streaming: max wait for the stream to start and between chunks. `0` falls back to the SDK default. |
| `SDK_MAX_RETRIES` | `0` | The provider SDKs' own retry count. The gateway owns retries; leave at `0`. |
| `STREAM_RESTART_ON_FAILURE` | `false` | `stream_chat()` library only: restart on the next provider when one fails after yielding chunks, with a `restart` marker chunk. See "Mid-stream restart". `STREAM_MAX_RESTARTS` (default 1) bounds it. |
| `FIRST_TOKEN_TIMEOUT_SECONDS` | unset | `stream_chat()`: fail over if no first chunk within this many seconds (tightens `STREAM_IDLE_TIMEOUT_SECONDS` for the first chunk only). |
| `CALL_DEADLINE_SECONDS` | `90` | Wall-clock budget for one call across all retries and failovers. `0` disables it. |
| `TOOL_RESULT_MAX_CHARS` | `0` | Truncate `role: "tool"` message text above this many characters, with a marker, before `chat()`/`stream_chat()` send it. `0` disables it. |
| `TRACE_INCLUDE_PROMPTS` | `false` | Include (PII-masked) prompt text in traces |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | — | Any OTLP collector (Langfuse, Grafana Cloud, ...) |
| `OTEL_EXPORTER_OTLP_HEADERS` | — | Comma-separated `key=value` pairs |
| `GATEWAY_API_KEYS` | — | Comma-separated bearer keys the HTTP service accepts. **Unset = open, no auth** — set this before deploying. |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-key request cap, in-process. `0` disables it. |
| `MAX_TOKENS_CEILING` | `4000` | Reject a request if `max_tokens` exceeds this. `0` disables it. |
| `MAX_PROMPT_CHARS` | `32000` | Reject a request if total message content exceeds this many characters. `0` disables it. |
| `MAX_IMAGE_BYTES` | `10000000` | Reject a request if the total decoded size of all `data:` URI images exceeds this. `0` disables it. |
| `STREAM_WRITE_TIMEOUT_SECONDS` | `30` | HTTP service: close an SSE stream (and its upstream request) when one write to the client blocks this long. `0` disables it. |
| `MAX_CONCURRENT_STREAMS` | `256` | HTTP service: open SSE streams per process; over it, `503`. `0` disables it. |
| `STREAM_HEARTBEAT_SECONDS` | `15` | HTTP service: send an SSE `: keepalive` comment after this many idle seconds. `0` disables it. |
| `SHUTDOWN_GRACE_SECONDS` | `20` | HTTP service: on shutdown, wait this long for in-flight non-streaming calls before ending open streams with an error event. `0` skips the wait. |
| `ALLOW_INSECURE_BASE_URLS` | `false` | Allow `http://` and localhost/private-address base URLs (`OPENAI_COMPAT_BASE_URL`, `HUGGINGFACE_BASE_URL`, `AZURE_ENDPOINT`). Off by default since 0.31.0; set `true` only for a local model server |
| `STREAM_MAX_TOOL_ARGUMENTS_CHARS` | `1000000` | Per tool call's streamed arguments; past it `StreamTooLargeError`. `0` disables it |
| `STREAM_MAX_TOTAL_CHARS` | `16000000` | Whole stream (text plus all tool-call arguments); past it `StreamTooLargeError`. `0` disables it |
| `MAX_RESPONSE_BODY_BYTES` | `33554432` | One non-streamed provider response body; past it `ResponseTooLargeError`. `0` disables it |
| `MAX_SSE_EVENT_BYTES` | `8388608` | One SSE event from a provider. `0` disables it |
| `MAX_STREAM_BYTES` | `134217728` | Everything one provider SSE stream sends. `0` disables it |
| `MAX_REQUEST_BYTES` | `16777216` | HTTP service: raw request body ceiling, checked before parsing. `0` disables it |
| `SSL_VERIFY` | `true` | TLS certificate verification for provider calls. Set `false` only behind a corporate SSL-inspection proxy. |
| `PROVIDER_METADATA` | `{}` | JSON object: per-provider residency / retention / training / DPA assertions; see [Provider policy](#provider-policy-and-cost-controls-050) |
| `POLICY_RESIDENCY` | — | Only providers whose asserted region equals this (e.g. `eu`) |
| `POLICY_REQUIRE_ZERO_RETENTION` | `false` | Only providers asserted `retention="zero"` |
| `POLICY_FORBID_TRAINING` | `false` | Only providers asserted not to train on your data |
| `POLICY_REQUIRE_DPA` | `false` | Only providers asserted to have a DPA |
| `POLICY_ONLY` / `POLICY_IGNORE` | — | Comma-separated provider ids to allow exclusively / to skip |
| `POLICY_REQUIRE_PARAMETERS` | `false` | Exclude providers/models that can't honor every parameter of the request |
| `POLICY_MAX_COST_USD` | `0` | Per-call cost cap; `0` disables it |
| `POLICY_SORT` | `order` | Chain ordering: `order` (as `PROVIDER_ORDER`) or by price |
| `MODEL_PRICES` | `{}` | JSON overrides for the built-in USD-per-million-token price table |

## AI-output provenance (0.43.0)

Machine-readable "this is AI-generated" marking with minimal disclosure by default, for transparency duties such as EU AI Act
Art. 50(2). It is opt-in and additive. The library holds no keys and makes no network calls;
signing stays in your application. Nothing here is legal advice: check with counsel which of your
outputs are in scope and which exceptions apply.

```python
from llm_gateway import Provenance

prov = Provenance(
    provider="anthropic",
    model="model-x",
    request_id="req-1",
    app="my-app",
    surface="chat",
    prompt_version="v3",
)
prov.c2pa_assertion()  # c2pa.actions assertion, digitalSourceType trainedAlgorithmicMedia
prov.http_headers()  # X-AI-Generated: true, X-AI-Created, X-AI-App (no provider or model)
prov.pdf_metadata()  # Creator / Keywords / DigitalSourceType for PDF or XMP exports
prov.http_headers(include=("provider", "model"))  # opt-in detail, internal or audit use
```

For real calls use `completion.provenance(app=..., surface=..., prompt_version=...)`, or
`provenance_of(chat_result, provider="...")` for a `ChatResult` and
`provenance_of(delta)` for the usage chunk of `stream_chat()`. `app`, `surface` and
`prompt_version` are free text you choose; the default output of every renderer carries only the
AI-generated flag, the digital source type, the creation time and `app` (when you set it).
Provider, model, request id, surface and prompt version appear only when you pass
`include=(...)` (or `"all"`) to a renderer, or to `AppendMarker(include=...)`, for internal or audit
use. They are never needed for the marking itself; the library gives them no meaning. Header values are
forced to single-line printable ASCII.

Audio, images and video go through a `Marker` (`mark(data, mime, provenance) -> bytes`,
`verify(data, mime) -> mapping | None`) that you inject, backed by a `Signer` you own.
`NoopMarker` returns data unchanged (it does not mark; tests and local dev only). `AppendMarker`
is a reference showing the contract; it is not C2PA. No c2pa binaries are vendored.

Adopting in a new app:

1. Call `result.provenance(app="<name>", surface="<where shown>", prompt_version="<id>")` after each call.
2. Attach `http_headers()` to API responses and `pdf_metadata()` to exports.
3. Implement `Marker` for media (for example over a C2PA tool) and a `Signer` over your KMS or signing service.
4. Keep keys, certificates and the signing service in the app; rotate and monitor them there.
5. Show a visible disclosure in the UI where the rules require one; headers and metadata alone do not satisfy that.
6. Mark media after generation and before storage or delivery, and test `verify()` on what you ship.

## Privacy layer (reversible redaction)

`llm_gateway.privacy` puts a redaction step in front of any call and an
explicit policy on what comes back. It is provider-agnostic and adds no
dependency.

<!-- example: privacy -->
```python
import re
from llm_gateway import PrivacyLayer, Privacy, OutputPolicy, Span

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


class MyRedactor:  # the Redactor protocol: text -> spans
    def detect(self, text):
        for m in EMAIL.finditer(text):
            yield Span(m.start(), m.end(), "email")


events = []
layer = PrivacyLayer(strict=True, on_audit=events.append)
privacy = Privacy(redactor=MyRedactor(), output=OutputPolicy.RESTORE)
completion = await layer.complete_with_usage(
    system="Draft a reply.", prompt="Write to ada@example.com", privacy=privacy
)
# The provider saw "Write to [email_1]"; completion.text has the address back.
# also: layer.chat(messages=..., privacy=...) and layer.stream_chat(...)
```

- **Redaction** covers the system prompt, the user prompt, every chat message
  (string or content parts), assistant tool-call arguments and tool results.
  The same value always maps to the same token, different values never share
  one. Tokens are `[kind_N]` (`[person_1]`); `TokenFormat(numbered=False)`
  gives `[kind]`, in which case a second value of a kind gets no token (it is
  removed) so a restore can never swap two people.
- **Vault**: one per call, in memory only. Its `repr` shows a count, it cannot
  be pickled or copied, and it is cleared when the call ends, also on error.
- **Output policy**, chosen on every call: `RESTORE` (tokens this call issued
  become the original value again: for text only the data owner sees), `STRIP`
  (they are removed: for anything stored or that may describe a third party;
  `strip_pattern` also removes an app's own placeholder vocabulary), `PASSTHROUGH`.
  It is applied to `Completion.text`, to `Completion.parsed` (a pydantic model is
  re-validated; if the policy leaves it invalid the call raises
  `InvalidOutputError` instead of leaking a token), and to tool-call arguments.
- **Strict mode**: `PrivacyLayer(strict=True)` raises `PrivacyPolicyMissingError`
  for a call with no `privacy=`, before anything is sent. Opting out is
  explicit and states why: `Privacy.passthrough("public job ad")`.
- **Streaming**: a token split across chunks (also inside tool-call
  arguments) is held back until it is complete, then restored or stripped.
- **Placeholders vs real text**: placeholder-shaped text already in the input
  (a literal `[person_1]`) is reserved: the layer never issues that token, so a
  model echoing it is not "restored" into someone else's value. A redaction
  `kind` must be 1-31 letters, digits, space, `_` or `-` (else `ValueError`).
- **Isolation**: the vault, output state and stream filters are created per call
  and never shared, so concurrent requests cannot see each other's values. In
  streamed tool-call arguments a restored value is JSON-escaped, and text held
  back for a split token is flushed before the finishing delta.
- **Opt-in**: `chat()`, `stream_chat()` and `complete_with_usage()` are unchanged;
  nothing is redacted unless you call through a `PrivacyLayer`. The layer wraps
  the normal entry points, so secret redaction and tool validation still apply
  to the (already redacted) request.
- **Audit hook**: `on_audit(AuditEvent)` receives counts per kind, the policy,
  the number restored and stripped, and the passthrough reason. Never a value.

**Limits.** The layer is only as good as your `Redactor`: it finds nothing by
itself (the built-in `mask_pii()` is a separate, log-oriented masker). It
redacts message *text*; `tools` definitions, `tool_choice`, `model`, image
parts and other keyword arguments are sent as given. A model that rewrites a
token (`[email_1]` becomes "email 1") cannot be restored. The vault lives for
one call, so a token from one call means nothing in the next. Redaction
reduces what the provider sees; it is not an anonymisation guarantee.

## Shutdown: `aclose()`

The gateway caches one SDK client (and, for Azure/Vertex, credentials) per
provider. Call `await llm_gateway.aclose()` once when your application stops so
connections close cleanly; it never raises, and clients are rebuilt lazily if
you call the gateway again. The HTTP service does this for you.

<!-- example: lifespan -->
```python
from contextlib import asynccontextmanager

from fastapi import FastAPI
from llm_gateway import aclose, complete


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield  # the app serves requests here
    await aclose()  # shutdown: close provider clients


app = FastAPI(lifespan=lifespan)


@app.get("/hello")
async def hello() -> dict[str, str]:
    return {"text": await complete(system="Be brief.", prompt="Say hello.")}
```

## PII masking

`llm_gateway.pii.mask_pii()` redacts emails, phone numbers, IBANs, card
numbers, and PESEL-shaped national IDs from text before it's traced. It's a
best-effort regex-based redactor, not a certified PII detector.

## Safety layer for a new app

Every app gets the same two protections from the library, opt-in and offline:

1. **PII out.** `safe_privacy(protected={"PERSON": [user_name]})` returns a `Privacy` policy for `PrivacyLayer`:
   `PatternRedactor` (checksum-validated email, phone, EU IBAN, card, PESEL, NIP; `PII_KINDS`) plus
   `ProtectedValues` (strings you already know, case-insensitive, whole words) become `[KIND_n]` placeholders
   before the provider sees them. `output=OutputPolicy.RESTORE` puts them back in a reply only the owner sees,
   `STRIP` removes them for stored or shared text. Combine your own detector with `CompositeRedactor`.
2. **Injection in.** Fence every untrusted string with `wrap_untrusted`; `neutralize_markers(text,
   markers=[...], tags=[...])` removes look-alikes of your own prompt delimiters (spacing, case, full-width
   brackets, hidden characters); `unfence` strips fenced blocks a model echoes back; gate sensitive tools with
   `gate_tool_calls`.
3. **Output out.** `sanitize_model_text` neutralises images, scripts and long exfiltration links in text that
   leaves your renderer; `Canary` / `CanaryStreamFilter` detect a prompt dump; `classify_probe` counts
   extraction and override attempts.
4. **Test it.** `llm_gateway.injection_corpus.cases(category)` is a synthetic hostile-input corpus for your
   own test suite. None of this makes a model ignore injected text; the enforceable control stays the tool gate.

## Task-aware router (`llm_gateway.task_router`)

Pick the best `provider/model` per task instead of a fixed chain. Deterministic, offline, opt-in;
see `docs/router.md` for the determinism table. The library holds no app names, keys or prompts.

```python
from llm_gateway import GatewayConfig
from llm_gateway.task_router import (
    Candidate,
    QualityTable,
    TaskProfile,
    route,
    shadow_route,
)

config = GatewayConfig()
scoring = TaskProfile(
    "scoring", quality=0.7, cost=0.2, latency=0.1, requires=("structured_output",)
)
# Data the app owns (QualityTable.from_json(path) loads the same shape); optional.
quality = QualityTable.from_mapping({"scoring": {"anthropic/claude-haiku-5-5": 0.8}})
candidates = [Candidate("anthropic", "claude-haiku-5-5"), Candidate("openai", "gpt-5")]

decision = route(scoring, candidates, config=config, quality=quality)
decision.chain  # best first, then fallbacks
print(decision.explain())  # per candidate: filtered (why) or score parts

# Shadow mode: log what the router would pick, keep using your own chain.
result = shadow_route(scoring, candidates, current=["anthropic/claude-haiku-5-5"], config=config)
result.would_pick, result.differs  # also set on the span as llm_gateway.router.*
```

Filters come first (policy and region, features, `allowed_models`, `min_context_tokens`, retired
models, open circuit breakers); the survivors are scored on quality (neutral 0.5 when unknown), cost
(`pricing.py`) and latency (`LatencyBook`), with a stable tie-break. `resolve_chain(order, None)`
returns `order` unchanged. `InMemoryLearner` (`record_outcome(task, model, Signal(...))`, Beta
update) is off unless you set `enabled=True`.

## Guardrails, and what's deliberately not solved here

What the gateway does:
- **Per-key rate limiting** (`RATE_LIMIT_PER_MINUTE`) — in-process sliding
  window, keyed by the caller's bearer key. Per-instance only: under Cloud
  Run horizontal scale-out the effective ceiling is up to
  `max_instances × RATE_LIMIT_PER_MINUTE`, not an exact global limit. Good
  enough for basic abuse protection on a single-tenant gateway; a shared
  store (Redis) would be needed for an exact cross-replica limit.
- **Request size ceilings** (`MAX_TOKENS_CEILING`, `MAX_PROMPT_CHARS`,
  `MAX_IMAGE_BYTES`) — reject obviously-abusive payloads before they reach
  a provider.
- **PII-masked tracing** — see above.
- **`GET /v1/models` availability** reflects real state: whether a
  provider's key is configured and whether its circuit breaker is
  currently open, not just a static list. Requires the same bearer auth as
  every other endpoint when `GATEWAY_API_KEYS` is set — it used to be
  reachable without a key even then, which leaked provider-configuration
  state to unauthenticated callers; fixed.

What it does *not* do, on purpose:
- **Prompt injection defense.** (Helpers exist, see "Untrusted content and
  prompt injection" below.) There is no technical fix for this at a
  gateway layer — the gateway relays `system`/`prompt` text and has no way
  to distinguish malicious content from legitimate content (true of every
  LLM gateway, not a gap specific to this one). That defense belongs in the
  calling application: how it constructs prompts, scopes tool use, and
  validates model output.
- **Volumetric DDoS protection.** The rate limiting above is abuse
  protection, not network-layer DDoS mitigation. That needs Cloud Armor (or
  equivalent) in front of Cloud Run — deliberately not added while this is
  a single-tenant gateway for internal use, not a public-facing product.

### Untrusted content and prompt injection

Opt-in helpers for hosts that pass web pages, emails, job ads or tool results to a model:

```python
from llm_gateway import chat, gate_tool_calls, wrap_untrusted

page = wrap_untrusted(html_text, source="job-ad", max_chars=20_000)
prompt = f"Summarise this posting.\n{page}"

result = await chat(messages=[{"role": "user", "content": prompt}], tools=tools)
allowed, denied = await gate_tool_calls(
    result.tool_calls, sensitive={"send_email", "delete_item"}, approve=ask_the_user
)
# run `allowed`; append d.message() for each d in `denied`
```

- `wrap_untrusted` uses a random per-call fence, removes `<<<`/`>>>` from the content so it cannot
  close the block, and strips invisible characters and HTML comments (`sanitize_untrusted`,
  also usable alone; `sanitize=False` disables).
  Since 0.38 the removal runs to a fixpoint (`<<>>><` cannot reassemble into `<<<`), also covers
  fullwidth and angle-quote lookalikes of the markers, and hidden characters are stripped before
  HTML comments so they cannot split `<!--`. Wrapping an already wrapped block is safe: the inner
  markers are neutralised, so it stays data inside one block. The fence is 128 random bits per call;
  the closing fence is appended after truncation, so `max_chars` cannot cut it off.
- `tool_result_message(call_id, text, source=...)` (0.38) builds a `role: "tool"` message with the
  result wrapped. The library never wraps tool results for you: wrap every external tool result
  (fetched pages, emails, files) yourself, or the model sees it unfenced. `ApprovalDenied.message()`
  sanitises the model-chosen tool name it echoes back.
- `gate_tool_calls` fails closed: a sensitive tool needs `approve(call) is True`.
- Tool-result size caps already exist (`tool_result_max_chars`); traces are PII-masked.

Threat model. These reduce risk; they do not remove it. A model can still follow instructions
inside a fence, so never use fencing for a security decision. What is enforced in code is the
approval gate: model output cannot run a sensitive tool without your callback. Keep tools
least-privilege, validate arguments (`check_tool_calls`), and treat model output as untrusted too.

### Streaming

`"stream": true` returns Server-Sent Events, chunk-shaped like OpenAI's own
streaming (`chat.completion.chunk`, ending with `data: [DONE]`) — works with
`ChatOpenAI(streaming=True)`/`.stream()` the same way non-streaming does.

Fallback across providers only happens **before the first chunk** is sent —
once a byte has reached the client, there's no way to un-send it, so a
mid-stream failure ends the stream (as an OpenAI-shaped error event, not a
silently truncated connection) rather than silently retrying elsewhere. A
failure before anything is sent (auth, connection, immediate rate limit)
falls back exactly like the non-streaming path.

Tool-call arguments stream as fragments the same way OpenAI's own API does
— the first fragment carries `id`/`name`, later ones carry only argument
text — so client-side aggregation code (e.g. LangChain's) works unmodified
regardless of which provider actually served the request.

### Multi-modal (images)

OpenAI's multi-part content format works in messages —
`"content": [{"type": "text", "text": "..."}, {"type": "image_url", "image_url": {"url": "..."}}]`
— for both `data:` URIs and plain `https://` URLs. Passed through as-is for
OpenAI/Groq/Azure; translated to Anthropic's `image`/`source` block format
internally. Images aren't counted against `MAX_PROMPT_CHARS` (only text
parts are); the decoded size of `data:` URI images is instead bounded
separately by `MAX_IMAGE_BYTES` — `https://` URLs aren't counted there
either, since the gateway never fetches them itself (the provider does), so
there's no local payload to bound.

### Usage metering

`GET /v1/usage` (authenticated) returns the *calling key's own* cumulative
usage — request count, input/output tokens, and when tracking started. A
key can only ever see its own usage. In-process and ephemeral (resets on
restart, not shared across Cloud Run replicas — same tradeoff as rate
limiting); this is cost *visibility*, not a billing system, and a valid key
still has unlimited spend within its rate-limit window.

## Upgrading from 0.28.0 to 0.35.0

Nothing was removed and no signature changed incompatibly. These are the changes a consumer
pinned at 0.28.0 may need to handle (details in `CHANGELOG.md`):

1. **Base URLs must be `https://` and public (0.31.0).** `openai_compat_base_url`,
   `huggingface_base_url` and `azure_endpoint` naming `http://`, `localhost` or a private,
   loopback or unspecified IP now fail config validation. For a local model server set
   `allow_insecure_base_urls=True` (`ALLOW_INSECURE_BASE_URLS=true`). A Vertex model id with
   `..`, `/`, `?`, `#`, `%` or whitespace raises `InvalidRequestError`.
2. **`cost_usd` can be `None` (0.33.0).** A reply that reports no token usage (some
   `openai_compat` / `huggingface` hosts) used to cost `0.0`; now `Completion.cost_usd`,
   `AttemptReport.cost_usd` and `cost_usd()` return `None`, and `Completion.usage_reported` is
   `False`. Ledgers and budget code must treat `None` as unknown, not free.
3. **Response size caps (0.32.0).** `max_response_body_bytes`, `max_sse_event_bytes` and
   `max_stream_bytes` raise `ResponseTooLargeError` (an `InvalidOutputError`: fails over, no
   breaker count). Normal replies never reach the defaults; catch it if you catch
   `StreamTooLargeError` already.
4. **Deadlines (0.29.0).** `deadline_seconds=` that is non-positive, non-finite or not a number
   raises `InvalidRequestError`. `repair_attempts` calls now share the first call's budget, so a
   call that used to overrun now raises `LLMDeadlineExceeded` sooner.
5. **Estimates include the Claude fallback (0.30.0).** `estimate_max_cost()` and
   `ProviderPolicy.max_cost_usd` price `claude_model_fallback` too: reserves go up, and an
   unpriced fallback makes `max_cost_usd` `None`.
6. **Idempotency keys (0.25.0, 0.26.0).** Opt-in. Reusing a key with a different request raises
   `InvalidRequestError`; a second open `stream_chat()` with the same key does too.
7. **Tool-call validation (0.34.0, 0.35.0).** Opt-in (`validate_tool_calls="error"` raises the
   new `ToolCallInvalidError`, an `InvalidOutputError`). Default `"off"`.
8. **Config error text (0.27.0).** Validation messages now read `<field> <problem>. Got
   <value>. Fix: <how>.`; existing phrases such as "must be one of" are kept.

## Known v1 limitations

- Usage/rate-limit state doesn't survive a restart or scale-out beyond one
  Cloud Run replica.
- `GATEWAY_API_KEYS` is a flat, static list — no per-key labels, expiry, or
  revocation short of editing the secret and redeploying. Fine for a
  handful of consuming apps; would need real key-management (a store +
  admin API) beyond that.

## Evaluating a new app (`llm_gateway.evals`)

`pip install "llm-gateway[evals]"` adds a zero-cost quality toolkit. It never calls a model
itself: it prepares packets and scores outputs produced elsewhere (for example by Claude Code
subagents), or runs your own callable via `run_cases(cases, fn, "v1")`.

1. Write `cases.jsonl`: one `Case` per line (`id`, `turns` or `message`, `must`, `must_not`,
   `tags`, `language`, `checks`); multi-turn cases list several user turns.
2. Generate replies per variant (prompt version) and save them with `dump_samples`.
3. Add app-specific checks with `@register_check("name")`, then list them in a case's `checks`.
4. `check_case(case, sample.replies)` runs them first: length caps, forbidden/required patterns,
   cross-turn repetition, language hook. A failed deterministic check is final.
5. `build_packets(cases, samples, "out/")` writes shuffled anonymous batches plus the private
   `key.json`; have blind judges write `out_*.json` next to each batch.
6. `collect_judgments("out/")` maps every id back through the key and fails on gaps or unknown ids.
7. `aggregate(...)` gives per-case numbers, `by_tag(...)` per-tag, `compare(...)` the A/B delta
   (differences under 0.3 are noise; rerun a case that fails once, fix only if it fails twice).
8. Calibrate the judge with human labels (`save_labels`/`load_labels`, `judge_vs_human`:
   agreement and Cohen's kappa) before trusting its absolute numbers.
9. Log each run with `RunLog("evals/log.md").append(title, summary, data)`.
10. Judges are the same vendor and samples are small: use this for A/B and regressions, not
    absolute quality claims.

## Development

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pip install pip-audit && .venv/bin/pip-audit
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/pytest -q
```

## Deployment

See `infra/terraform/` for the Cloud Run + Artifact Registry + Secret
Manager + Workload Identity Federation + Cloud KMS setup this repo deploys
with via `.github/workflows/ci.yml` on every push to `main`.

Provider API keys and `GATEWAY_API_KEYS` are managed with
[SOPS](https://github.com/getsops/sops), encrypted against a Cloud KMS key
(`kms.tf`) — the ciphertext (`infra/terraform/secrets.enc.yaml`) is safe to
commit; only principals with `roles/cloudkms.cryptoKeyEncrypterDecrypter` on
that key can decrypt it. To set or rotate a value:

```bash
cd infra/terraform
sops secrets.enc.yaml   # opens decrypted in $EDITOR, re-encrypts on save
git commit -am "rotate secrets" && git push   # CI applies the new values
```

### Changing provider order / models

`provider_order`, `claude_model`, `groq_model`, `openai_model` are Terraform
variables (`infra/terraform/variables.tf`) wired straight to Cloud Run env
vars — that's the versioned, reviewable path (edit, commit, push, CI
redeploys in ~2 min).

For an instant change with no rebuild/redeploy, update the live Cloud Run
revision's env vars directly:

```bash
gcloud run services update llm-gateway --region=us-central1 \
  --update-env-vars PROVIDER_ORDER=groq,anthropic,CLAUDE_MODEL=claude-opus-4-7
```

This takes effect in seconds, but it's a manual override, not a config
change: the next `terraform apply` (i.e. the next push to `main`) resets
Cloud Run's env vars back to whatever `variables.tf` says. Treat it as a
temporary/emergency lever — reflect anything you want to keep back into
Terraform.

See `secrets.yaml.example` for the full key list and first-time setup.
