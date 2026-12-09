"""llm_gateway — a small, self-hosted multi-provider LLM gateway.

Use it in-process:

    from llm_gateway import complete, GatewayConfig
    text = await complete(system="...", prompt="...", config=GatewayConfig())

Token usage, structured output and prompt caching:

    from llm_gateway import complete_with_usage
    result = await complete_with_usage(
        system="...", prompt="...", output_schema=MyModel, cache_system=True
    )
    result.parsed, result.provider, result.usage.input_tokens

Tool-calling / ReAct-style agents:

    from llm_gateway import chat, GatewayConfig
    result = await chat(messages=[...], tools=[...], config=GatewayConfig())
    if result.tool_calls:
        ...

Or run it as an HTTP service (see `llm_gateway.service`) with an
OpenAI-compatible `/v1/chat/completions` API — including `tools`, so
LangGraph's prebuilt ReAct agent works against it with zero custom code,
just point `ChatOpenAI(base_url=...)` at it.
"""

from .actionlog import ActionLog, Verification
from .actions import (
    ActionGuard,
    ActionPolicy,
    ActionRequest,
    ApprovalHandler,
    Decision,
    DeclarativeEngine,
    PolicyEngine,
    Rule,
)
from .attempts import AttemptHook, AttemptReport
from .breaker import reset as reset_circuit_breakers
from .breaker import snapshot as circuit_breaker_status
from .chat import chat
from .config import GatewayConfig
from .errors import (
    AllProvidersExhaustedError,
    EmptyCompletionError,
    FailureClass,
    FirstTokenTimeoutError,
    GatewayNotConfiguredError,
    InvalidOutputError,
    InvalidRequestError,
    LLMDeadlineExceeded,
    ModelRetiredError,
    OutputTruncatedError,
    PolicyViolationError,
    ProviderAuthError,
    ProviderFailure,
    ResidencyViolationError,
    ResponseTooLargeError,
    StreamTooLargeError,
    ToolCallInvalidError,
    ToolCallTruncatedError,
    UnsupportedCapabilityError,
)
from .estimate import CostEstimate, RoutableModel, estimate_max_cost, routable_models
from .output_guard import Canary, CanaryStreamFilter, classify_probe, sanitize_model_text
from .pii import mask_pii
from .pii_detect import PII_KINDS, PatternRedactor
from .policy import BudgetCheck, ProviderMetadata, ProviderPolicy
from .pricing import LongContextTier, ModelPrice
from .privacy import (
    AuditEvent,
    OutputPolicy,
    Privacy,
    PrivacyLayer,
    PrivacyPolicyMissingError,
    Redactor,
    Span,
    TokenFormat,
    Vault,
)
from .provenance import (
    TRAINED_ALGORITHMIC_MEDIA,
    AppendMarker,
    Marker,
    NoopMarker,
    Provenance,
    Signer,
    provenance_of,
)
from .providers import aclose_all as aclose
from .providers.base import ChatResult, StreamDelta, ToolCall, Usage
from .residency import residency_report
from .router import Completion, LLMError, complete, complete_with_usage
from .safety import CompositeRedactor, ProtectedValues, safe_privacy
from .streaming import stream_chat
from .task_router import (
    CandidateReport,
    InMemoryLearner,
    LatencyBook,
    OutcomeRecorder,
    QualityEntry,
    QualityTable,
    RoutingDecision,
    ShadowResult,
    TaskProfile,
    TaskRegistry,
    resolve_chain,
    shadow_route,
)
from .tool_validation import ToolCallIssue, check_tool_calls, tool_error_message
from .types import (
    AssistantMessage,
    ContentPart,
    FunctionCall,
    FunctionSpec,
    ImagePart,
    ImageUrl,
    Message,
    NamedFunction,
    NamedToolChoice,
    SystemMessage,
    TextPart,
    ToolCallMessagePart,
    ToolChoice,
    ToolMessage,
    ToolSpec,
    UserMessage,
)
from .untrusted import (
    ApprovalDenied,
    UntrustedContent,
    gate_tool_calls,
    neutralize_markers,
    sanitize_untrusted,
    tool_result_message,
    unfence,
    wrap_untrusted,
)

__all__ = [
    "CandidateReport",
    "InMemoryLearner",
    "LatencyBook",
    "OutcomeRecorder",
    "QualityEntry",
    "QualityTable",
    "RoutingDecision",
    "ShadowResult",
    "TaskProfile",
    "TaskRegistry",
    "resolve_chain",
    "shadow_route",
    "Provenance",
    "ActionGuard",
    "ActionLog",
    "ActionPolicy",
    "ActionRequest",
    "ApprovalHandler",
    "DeclarativeEngine",
    "Decision",
    "PolicyEngine",
    "Rule",
    "Verification",
    "provenance_of",
    "Marker",
    "Signer",
    "NoopMarker",
    "AppendMarker",
    "TRAINED_ALGORITHMIC_MEDIA",
    "InvalidRequestError",
    "ProviderFailure",
    "FailureClass",
    "ProviderPolicy",
    "ProviderMetadata",
    "LongContextTier",
    "ModelPrice",
    "CostEstimate",
    "RoutableModel",
    "estimate_max_cost",
    "routable_models",
    "BudgetCheck",
    "PolicyViolationError",
    "UnsupportedCapabilityError",
    "ModelRetiredError",
    "ResidencyViolationError",
    "residency_report",
    "complete",
    "complete_with_usage",
    "Completion",
    "Usage",
    "chat",
    "stream_chat",
    "ChatResult",
    "StreamDelta",
    "ToolCall",
    "ToolCallIssue",
    "check_tool_calls",
    "tool_error_message",
    "ApprovalDenied",
    "UntrustedContent",
    "gate_tool_calls",
    "sanitize_untrusted",
    "neutralize_markers",
    "unfence",
    "Canary",
    "CanaryStreamFilter",
    "classify_probe",
    "sanitize_model_text",
    "PII_KINDS",
    "PatternRedactor",
    "CompositeRedactor",
    "ProtectedValues",
    "safe_privacy",
    "tool_result_message",
    "wrap_untrusted",
    "FirstTokenTimeoutError",
    "ResponseTooLargeError",
    "StreamTooLargeError",
    "AttemptReport",
    "AttemptHook",
    "ToolCallInvalidError",
    "ToolCallTruncatedError",
    "OutputTruncatedError",
    "LLMError",
    "LLMDeadlineExceeded",
    "GatewayNotConfiguredError",
    "AllProvidersExhaustedError",
    "InvalidOutputError",
    "EmptyCompletionError",
    "ProviderAuthError",
    "GatewayConfig",
    "mask_pii",
    "AuditEvent",
    "OutputPolicy",
    "Privacy",
    "PrivacyLayer",
    "PrivacyPolicyMissingError",
    "Redactor",
    "Span",
    "TokenFormat",
    "Vault",
    "circuit_breaker_status",
    "reset_circuit_breakers",
    "aclose",
    "AssistantMessage",
    "ContentPart",
    "FunctionCall",
    "FunctionSpec",
    "ImagePart",
    "ImageUrl",
    "Message",
    "NamedFunction",
    "NamedToolChoice",
    "SystemMessage",
    "TextPart",
    "ToolCallMessagePart",
    "ToolChoice",
    "ToolMessage",
    "ToolSpec",
    "UserMessage",
]
