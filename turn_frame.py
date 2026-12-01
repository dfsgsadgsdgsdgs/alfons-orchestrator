"""Semantic turn contracts for Alfons's Hermes runtime plugin.

The frame is deliberately small and structured.  It is advice for the
orchestrator, while tool permissions remain runtime-enforced separately.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
import hashlib
import hmac
import json
import re
from typing import Any, Iterable

try:
    from .role_registry import load_role_registry_snapshot, resolve_role
except ImportError:
    from role_registry import load_role_registry_snapshot, resolve_role


DIALOGUE_ACTS = {
    "chat",
    "capability",
    "followup",
    "meta_correction",
    "information_request",
    "action_request",
    "approval",
    "stop",
}
TASK_KINDS = {"none", "research", "local_read", "local_write", "automation", "mixed"}
SOURCES = {"web", "local", "session", "memory"}
SIDE_EFFECTS = {"none", "read", "write", "external"}
COMPLEXITIES = {"trivial", "bounded", "multistage"}
MAX_WORKPLAN_ITEMS = (1 << 63) - 1
DEFAULT_WORKPLAN_DEPTH = 3
DEFAULT_MAX_WORKER_ATTEMPTS = 3
# Compatibility names now mean the representable host ceiling, not a fixed
# implementation cap. Runtime policy is always supplied by the host ledger.
MAX_SUPPORTED_WORKPLAN_DEPTH = MAX_WORKPLAN_ITEMS
MAX_WORKPLAN_DEPTH = MAX_SUPPORTED_WORKPLAN_DEPTH
# These are semantic domains, not concrete tool names.  The parent may use
# more than one domain in a single turn; the child toolset is resolved only
# after this contract is built.
CAPABILITIES = {
    "web",
    "local",
    "session",
    "memory",
    "memory_write",
    "browser",
    "vision",
    "cron",
    "skills",
    "terminal",
    "write",
    "code",
    "planning",
    "project",
    "kanban",
    "homeassistant",
    "image_generation",
    "video",
    "video_generation",
    "desktop",
    "speech",
    "x_search",
    "spotify",
    "communication",
    "urgent",
    "code_execution",
    "verification",
    "review",
    "benchmark",
    "debug",
    "endpoint",
    "coordination",
}

# Models sometimes describe a semantic read capability using a concrete or
# legacy label.  Normalize only the unambiguous aliases; the runtime still
# grants tools from the resulting semantic capability set.
CAPABILITY_ALIASES = {
    "read": "local",
    "file": "local",
    "files": "local",
    "delegation": "coordination",
    "memory_write": "memory_write",
}

ROLE_CONTRACTS = set(load_role_registry_snapshot().roles)
ROLE_ALIASES = {**load_role_registry_snapshot().aliases, **load_role_registry_snapshot().route_aliases}
WORK_ITEM_ROLE_ALIASES = ROLE_ALIASES
MAX_WORK_TIMEOUT_SECONDS = 3600


def _bounded_text(value: Any, *, name: str, limit: int) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} must be non-empty")
    if len(text) > limit:
        raise ValueError(f"{name} exceeds {limit} characters")
    return text


def _string_list(value: Any, *, name: str, allowed: set[str] | None = None, limit: int = 16) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list")
    values = tuple(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))
    if len(values) > limit:
        raise ValueError(f"{name} has too many entries")
    if allowed is not None:
        invalid = sorted(set(values) - allowed)
        if invalid:
            raise ValueError(f"{name} contains unsupported values: {invalid}")
    return values


def _capability_list(value: Any, *, name: str, limit: int) -> tuple[str, ...]:
    values = _string_list(value, name=name, limit=limit)
    normalized = tuple(dict.fromkeys(CAPABILITY_ALIASES.get(item.lower(), item.lower()) for item in values))
    invalid = sorted(set(normalized) - CAPABILITIES)
    if invalid:
        raise ValueError(f"{name} contains unsupported values: {invalid}")
    return normalized


def _contains_forbidden_text(value: Any, forbidden_text: str) -> bool:
    """Detect a copied raw user message in structured child fields."""
    target = str(forbidden_text or "").strip()
    if not target:
        return False

    def walk(node: Any) -> bool:
        if isinstance(node, str):
            candidate = node.strip()
            return candidate == target or (len(target) >= 24 and target in candidate)
        if isinstance(node, dict):
            return any(walk(item) for item in node.values())
        if isinstance(node, (list, tuple)):
            return any(walk(item) for item in node)
        return False

    return walk(value)


@dataclass(frozen=True)
class WorkItem:
    """A bounded child mandate authored by main, never by raw user text."""

    item_id: str
    objective: str
    context: str
    role: str
    capabilities: tuple[str, ...]
    skills: tuple[str, ...]
    expected_evidence: tuple[str, ...]
    readback: str
    timeout_seconds: int = MAX_WORK_TIMEOUT_SECONDS
    side_effect: str = "read"
    semantic_lane: str | None = None
    criterion_id: str = ""

    @classmethod
    def from_mapping(cls, raw: Any, *, forbidden_text: str = "") -> "WorkItem":
        if not isinstance(raw, dict):
            raise ValueError("WorkItem must be an object")
        if _contains_forbidden_text(raw, forbidden_text):
            raise ValueError("raw user message cannot be passed to a WorkItem")
        snapshot = load_role_registry_snapshot()
        role = resolve_role(raw.get("role") or "worker", snapshot)
        if role == "main":
            raise ValueError("main role cannot be used as a child WorkItem")
        if role not in snapshot.child_roles:
            raise ValueError(f"unsupported WorkItem role: {role}")
        try:
            timeout = int(raw.get("timeout_seconds", MAX_WORK_TIMEOUT_SECONDS))
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout_seconds must be an integer") from exc
        if timeout <= 0 or timeout > MAX_WORK_TIMEOUT_SECONDS:
            raise ValueError(f"timeout_seconds must be between 1 and {MAX_WORK_TIMEOUT_SECONDS}")
        raw_side_effect = raw.get("side_effect") or "read"
        if isinstance(raw_side_effect, (list, tuple)):
            if len(raw_side_effect) != 1:
                raise ValueError("WorkItem side_effect must be one scalar value")
            raw_side_effect = raw_side_effect[0]
        side_effect = str(raw_side_effect).strip().lower()
        if side_effect not in SIDE_EFFECTS - {"none"}:
            raise ValueError(f"unsupported WorkItem side_effect: {side_effect}")
        capabilities = _capability_list(raw.get("capabilities"), name="capabilities", limit=16)
        if role in {"researcher", "reviewer"} and side_effect in {"write", "external"}:
            raise ValueError(f"{role} WorkItem must be read-only")
        if role in {"researcher", "reviewer"} and "write" in capabilities:
            raise ValueError(f"{role} WorkItem cannot request write capability")
        raw_lane = raw.get("semantic_lane")
        semantic_lane = None
        if raw_lane is not None and str(raw_lane).strip():
            semantic_lane = str(raw_lane).strip().lower().replace("-", "_")
        if role == "reviewer" and semantic_lane not in {None, "reviewer"}:
            raise ValueError(f"reviewer role cannot use semantic_lane={semantic_lane}")
        if role in {"coder", "debugger", "researcher"} and semantic_lane not in {None, role}:
            raise ValueError(f"{role} role cannot use semantic_lane={semantic_lane}")
        criterion_id = _bounded_text(raw.get("criterion_id"), name="criterion_id", limit=120) if raw.get("criterion_id") else ""
        return cls(
            item_id=_bounded_text(raw.get("item_id"), name="item_id", limit=120),
            objective=_bounded_text(raw.get("objective"), name="objective", limit=1200),
            context=str(raw.get("context") or "").strip()[:3600],
            role=role,
            capabilities=capabilities,
            skills=_string_list(raw.get("skills", []), name="skills", limit=12),
            expected_evidence=_string_list(raw.get("expected_evidence"), name="expected_evidence", limit=12),
            readback=_bounded_text(raw.get("readback"), name="readback", limit=700),
            timeout_seconds=timeout,
            side_effect=side_effect,
            semantic_lane=semantic_lane,
            criterion_id=criterion_id,
        )

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("capabilities", "skills", "expected_evidence"):
            data[key] = list(data[key])
        if data.get("semantic_lane") is None:
            data.pop("semantic_lane", None)
        if not data.get("criterion_id"):
            data.pop("criterion_id", None)
        return data


@dataclass(frozen=True)
class WorkPlan:
    """The only accepted delegation envelope from the user-facing main."""

    plan_id: str
    intent: str
    assumptions: tuple[str, ...]
    depth: int
    tasks: tuple[WorkItem, ...]
    dependencies: tuple[str, ...]
    roles: tuple[str, ...]
    capabilities: tuple[str, ...]
    skills: tuple[str, ...]
    expected_evidence: tuple[str, ...]
    side_effects: tuple[str, ...]
    completion_condition: str
    max_attempts: int = DEFAULT_MAX_WORKER_ATTEMPTS
    criteria: tuple[str, ...] = ()
    unresolved_criteria: tuple[str, ...] = ()
    settled_criteria: tuple[str, ...] = ()
    evidence_linkage: dict[str, Any] = field(default_factory=dict)
    research_scope: tuple[str, tuple[str, ...]] | None = None

    @classmethod
    def from_mapping(
        cls,
        raw: Any,
        *,
        forbidden_text: str = "",
        max_depth: int = DEFAULT_WORKPLAN_DEPTH,
        max_items: int = 12,
        max_attempts_limit: int = DEFAULT_MAX_WORKER_ATTEMPTS,
    ) -> "WorkPlan":
        if not isinstance(raw, dict):
            raise ValueError("WorkPlan must be an object")
        if _contains_forbidden_text(raw, forbidden_text):
            raise ValueError("raw user message cannot be passed to a WorkPlan")
        depth_value = raw.get("depth")
        if type(depth_value) is not int:
            raise ValueError("depth must be an integer")
        depth = depth_value
        if type(max_depth) is not int or max_depth <= 0 or max_depth > MAX_WORKPLAN_ITEMS:
            raise ValueError("max_depth must be a positive signed 64-bit integer")
        if depth < 1 or depth > max_depth:
            raise ValueError(f"delegation depth must be between 1 and {max_depth} (configured maximum)")
        if type(max_items) is not int or max_items <= 0 or max_items > MAX_WORKPLAN_ITEMS:
            raise ValueError("max_items must be a positive signed 64-bit integer")
        if (
            type(max_attempts_limit) is not int
            or max_attempts_limit < 1
            or max_attempts_limit > DEFAULT_MAX_WORKER_ATTEMPTS
        ):
            raise ValueError("max_attempts_limit must be between 1 and the supported attempt ceiling")
        max_attempts = raw.get("max_attempts", max_attempts_limit)
        if type(max_attempts) is not int or not 1 <= max_attempts <= max_attempts_limit:
            raise ValueError(f"max_attempts must be between 1 and {max_attempts_limit}")
        task_values = raw.get("tasks")
        if not isinstance(task_values, list) or not task_values:
            raise ValueError("WorkPlan.tasks must be a non-empty list")
        if len(task_values) > max_items:
            raise ValueError(f"WorkPlan.tasks has {len(task_values)} items; configured maximum is {max_items}")
        tasks = tuple(WorkItem.from_mapping(item, forbidden_text=forbidden_text) for item in task_values)
        snapshot = load_role_registry_snapshot()
        roles = _string_list(raw.get("roles"), name="roles", allowed=set(snapshot.roles), limit=len(snapshot.roles))
        if not set(roles).issuperset(item.role for item in tasks):
            raise ValueError("roles must include every WorkItem role")
        side_effects = _string_list(raw.get("side_effects"), name="side_effects", allowed=SIDE_EFFECTS, limit=4)
        criteria = _string_list(raw.get("criteria", []), name="criteria", limit=16)
        unresolved_criteria = _string_list(raw.get("unresolved_criteria", []), name="unresolved_criteria", limit=16)
        settled_criteria = _string_list(raw.get("settled_criteria", []), name="settled_criteria", limit=16)
        raw_linkage = raw.get("evidence_linkage")
        evidence_linkage = dict(raw_linkage) if isinstance(raw_linkage, dict) else {}
        scope = raw.get("research_scope")
        research_scope = None
        if scope is not None:
            if not isinstance(scope, dict) or set(scope) - {"subject_id", "dates"}:
                raise ValueError("research_scope must contain subject_id and optional dates")
            subject = " ".join(_bounded_text(
                scope.get("subject_id"), name="research_scope.subject_id", limit=180,
            ).casefold().split())
            dates = _string_list(scope.get("dates", []), name="research_scope.dates", limit=14)
            research_scope = (subject, tuple(sorted({_research_scope_date(value) for value in dates})))
        return cls(
            plan_id=_bounded_text(raw.get("plan_id"), name="plan_id", limit=120),
            intent=_bounded_text(raw.get("intent"), name="intent", limit=1200),
            assumptions=_string_list(raw.get("assumptions", []), name="assumptions", limit=12),
            depth=depth,
            tasks=tasks,
            dependencies=_string_list(raw.get("dependencies", []), name="dependencies", limit=24),
            roles=roles,
            capabilities=_capability_list(raw.get("capabilities"), name="capabilities", limit=16),
            skills=_string_list(raw.get("skills", []), name="skills", limit=16),
            expected_evidence=_string_list(raw.get("expected_evidence"), name="expected_evidence", limit=16),
            side_effects=side_effects,
            completion_condition=_bounded_text(raw.get("completion_condition"), name="completion_condition", limit=700),
            max_attempts=max_attempts,
            criteria=criteria,
            unresolved_criteria=unresolved_criteria,
            settled_criteria=settled_criteria,
            evidence_linkage=evidence_linkage,
            research_scope=research_scope,
        )

    def as_dict(self) -> dict[str, Any]:
        data = {
            "plan_id": self.plan_id,
            "intent": self.intent,
            "assumptions": list(self.assumptions),
            "depth": self.depth,
            "tasks": [task.as_dict() for task in self.tasks],
            "dependencies": list(self.dependencies),
            "roles": list(self.roles),
            "capabilities": list(self.capabilities),
            "skills": list(self.skills),
            "expected_evidence": list(self.expected_evidence),
            "side_effects": list(self.side_effects),
            "completion_condition": self.completion_condition,
            "max_attempts": self.max_attempts,
        }
        if self.criteria:
            data["criteria"] = list(self.criteria)
        if self.unresolved_criteria:
            data["unresolved_criteria"] = list(self.unresolved_criteria)
        if self.settled_criteria:
            data["settled_criteria"] = list(self.settled_criteria)
        if self.evidence_linkage:
            data["evidence_linkage"] = dict(self.evidence_linkage)
        if self.research_scope:
            subject, dates = self.research_scope
            data["research_scope"] = {"subject_id": subject, "dates": list(dates)}
        return data

    def audit_digest(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


_POLISH_MONTHS = (
    "stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca",
    "lipca", "sierpnia", "września", "października", "listopada", "grudnia",
)


def _research_scope_date(value: str) -> str:
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return date.fromisoformat(value).isoformat()
    if re.fullmatch(r"--[0-9]{2}-[0-9]{2}", value):
        return "--" + date.fromisoformat("2000-" + value[2:]).isoformat()[5:]
    numeric = re.fullmatch(r"([0-9]{1,2})[.\-/]([0-9]{1,2})(?:[.\-/]([0-9]{4}))?", value)
    named = re.fullmatch(r"([0-9]{1,2})\s+([a-ząćęłńóśźż]+)(?:\s+([0-9]{4}))?", value.casefold())
    if numeric:
        day, month, year = numeric.groups()
        month = int(month)
    elif named and named[2] in _POLISH_MONTHS:
        day, _, year = named.groups()
        month = _POLISH_MONTHS.index(named[2]) + 1
    else:
        raise ValueError("research_scope.dates must contain calendar dates")
    normalized = date(int(year) if year else 2000, month, int(day)).isoformat()
    return normalized if year else "--" + normalized[5:]


EVIDENCE_STATUSES = {"completed", "retry", "failed", "timeout", "blocked"}
MAX_READBACK_CHARS = 32768
SKILL_VIEW_REFERENCE_MIN_BYTES = 1200
HOST_REFERENCE_TOOLS = frozenset({"web_search", "web_extract", "browser_navigate", "browser_snapshot"})


def _canonical_json_bytes(value: str) -> bytes | None:
    """Canonicalize structured claims while rejecting ambiguous duplicate keys."""
    def _reject_duplicate_keys(pairs):
        result = {}
        for field, item in pairs:
            if field in result:
                raise ValueError("duplicate JSON key")
            result[field] = item
        return result

    try:
        parsed = json.loads(value, object_pairs_hook=_reject_duplicate_keys)
        return json.dumps(
            parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        return None


def _readback_claim_candidates(value: str) -> tuple[str, ...]:
    """Return strict full-value presentation variants for authenticated JSON.

    A child may put an otherwise complete JSON readback in Markdown inline
    code or a standalone JSON fence. Strip only a wrapper spanning the entire
    claim, and only if its contents parse as unambiguous JSON. The caller must
    still match the resulting candidate against the host-authenticated HMAC.
    """
    candidates = [value]
    inner = None
    if (
        len(value) > 2
        and value.startswith("`")
        and value.endswith("`")
        and not value.startswith("```")
        and not value.endswith("```")
    ):
        inner = value[1:-1]
    else:
        fence = re.fullmatch(
            r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*",
            value,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if fence:
            inner = fence.group(1)
    if inner is not None and _canonical_json_bytes(inner) is not None:
        candidates.append(inner)
    return tuple(candidates)


@dataclass(frozen=True)
class EvidenceReceipt:
    """Machine-readable receipt of work actually observed in one child turn."""

    status: str
    claims: tuple[str, ...] = field(default_factory=tuple)
    used_tools: tuple[str, ...] = field(default_factory=tuple)
    artifacts: tuple[str, ...] = field(default_factory=tuple)
    readback: tuple[str, ...] = field(default_factory=tuple)
    errors: tuple[str, ...] = field(default_factory=tuple)
    unresolved: tuple[str, ...] = field(default_factory=tuple)
    near_max_iterations: bool = False
    readback_matches_host_output: bool = False
    # Bounded host correlation only. Raw tool outputs and arguments never
    # cross this boundary.
    correlation: tuple[tuple[str, str, str, str, str], ...] = field(default_factory=tuple)
    host_observed_outputs: tuple[tuple[str, str, str, int, str, str, str | None, bool | None], ...] = field(default_factory=tuple)
    host_output_references: tuple[tuple[str, str, str, int, str], ...] = field(default_factory=tuple)
    verified_skill_views: tuple[str, ...] = field(default_factory=tuple)
    host_verified_provenance: bool = False
    web_output_references: tuple[tuple[str, str, int, str], ...] = field(default_factory=tuple)
    evidence_mode: str | None = None
    # Safe explanation for the initial host-receipt bounds guard. This contains
    # classifications and counts only, never keys, identifiers, HMACs, or output.
    host_receipt_diagnostic: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.status not in EVIDENCE_STATUSES:
            raise ValueError(f"unsupported EvidenceReceipt status: {self.status}")

    @classmethod
    def from_entry(cls, entry: Any, *, expected_readback: str = "") -> "EvidenceReceipt":
        if not isinstance(entry, dict):
            return cls(status="failed", errors=("child result was not an object",))
        raw_status = str(entry.get("status") or "failed").strip().lower()
        status = {
            "ok": "completed",
            "complete": "completed",
            "error": "failed",
        }.get(raw_status, raw_status)
        if status not in EVIDENCE_STATUSES:
            status = "failed"
        summary = str(entry.get("summary") or "").strip()
        claims = (summary[:3600],) if summary else ()
        traces = entry.get("tool_trace") if isinstance(entry.get("tool_trace"), list) else []
        used_tools = tuple(dict.fromkeys(
            str(item.get("tool") or "").strip()
            for item in traces
            if isinstance(item, dict)
            and item.get("status") != "error"
            and str(item.get("tool") or "").strip()
        ))
        artifacts = tuple(dict.fromkeys(
            str(entry.get(key) or "").strip()
            for key in ("summary_full_path", "artifact_path", "diagnostic_path")
            if str(entry.get(key) or "").strip()
        ))
        raw_readback = entry.get("readback")
        if isinstance(raw_readback, str):
            observed_readback = raw_readback.strip()
        elif isinstance(raw_readback, (list, tuple)):
            observed_readback = "; ".join(str(value).strip() for value in raw_readback if str(value).strip())
        else:
            observed_readback = ""
        if not observed_readback:
            for line in summary.splitlines():
                match = re.match(r"^\s*(?:readback|odczyt(?:\s+zwrotny)?)\s*:\s*(.+?)\s*$", line, re.IGNORECASE)
                if match:
                    observed_readback = match.group(1).strip()
                    break
        # The child summary/readback field is model-reported text, not content
        # captured by the host tool boundary. Keep it as a claim only; a
        # verified receipt requires host-captured output, which this adapter
        # does not currently provide.
        readback = ()
        non_error_reasons = {"completed", "max_iterations"} if status == "completed" else {"completed"}
        errors = tuple(dict.fromkeys(
            str(entry.get(key) or "").strip()
            for key in ("error", "exit_reason")
            if str(entry.get(key) or "").strip() and str(entry.get(key) or "").strip() not in non_error_reasons
        ))
        unresolved = tuple(dict.fromkeys(
            str(value).strip() for value in (entry.get("unresolved") or []) if str(value).strip()
        ))
        if observed_readback and {"read_file", "search_files", "web_search"}.intersection(used_tools):
            unresolved = tuple(dict.fromkeys((*unresolved, "child-reported readback is not host-observed")))
        near_max = bool(entry.get("near_max_iterations"))
        return cls(
            status=status,
            claims=claims,
            used_tools=used_tools,
            artifacts=artifacts,
            readback=readback,
            errors=errors,
            unresolved=unresolved,
            near_max_iterations=near_max,
        )

    @classmethod
    def from_host_tool_receipts(
        cls,
        records: Any,
        *,
        key: Any,
        expected_parent_session_id: Any,
        expected_child_session_id: Any,
        expected_run_id: Any,
        entry_status: Any,
        claimed_readback: Any = "",
        require_all_readbacks: bool = False,
        allow_delegate_output_reference: bool = False,
        allow_skill_view_output_references: tuple[str, ...] = (),
        claimed_call_ids: tuple[str, ...] = (),
        allow_read_file_references: bool = False,
    ) -> "EvidenceReceipt":
        """Build evidence solely from bounded, host-authenticated tool metadata.

        The per-run key and private records are supplied by the host adapter and
        must be popped there before persistence or model serialization. The
        record HMAC authenticates the metadata (including the keyed output
        fingerprint); raw tool output is intentionally unavailable here.
        """
        max_records = 64
        max_identity_chars = 256
        max_result_bytes = 16 * 1024 * 1024
        expected = (expected_parent_session_id, expected_child_session_id, expected_run_id)
        records_count = len(records) if isinstance(records, list) else None
        identity_names = ("parent_session_id", "child_session_id", "run_id")
        identity_states = {}
        for name, value in zip(identity_names, expected):
            if value is None or (isinstance(value, str) and not value.strip()):
                identity_states[name] = "missing"
            elif not isinstance(value, str):
                identity_states[name] = "invalid_type"
            elif len(value) > max_identity_chars:
                identity_states[name] = "too_long"
            else:
                identity_states[name] = "valid"
        if key is None:
            key_state = "missing"
        elif not isinstance(key, bytes):
            key_state = "invalid_type"
        elif len(key) != 32:
            key_state = "invalid_length"
        else:
            key_state = "valid"
        if not isinstance(records, list):
            records_state = "invalid_type"
        elif not records:
            records_state = "empty"
        elif records_count > max_records:
            records_state = "over_limit"
        else:
            records_state = "valid"
        if (
            not isinstance(key, bytes)
            or len(key) != 32
            or any(not isinstance(value, str) or not value or len(value) > max_identity_chars for value in expected)
            or not isinstance(records, list)
            or not records
            or records_count > max_records
        ):
            return cls(
                status="failed",
                errors=("host tool receipt missing or out of bounds",),
                host_receipt_diagnostic={
                    "records_state": records_state,
                    "records_count": records_count,
                    "records_limit": max_records,
                    "key_state": key_state,
                    "identity_states": identity_states,
                },
            )

        if isinstance(claimed_readback, str):
            readback_claims = (claimed_readback,)
        elif (
            isinstance(claimed_readback, (list, tuple))
            and len(claimed_readback) <= 8
            and all(isinstance(value, str) for value in claimed_readback)
        ):
            readback_claims = tuple(claimed_readback)
        else:
            return cls(status="failed", errors=("child readback claim missing or out of bounds",))
        if any(len(value) > MAX_READBACK_CHARS for value in readback_claims):
            return cls(status="failed", errors=("child readback claim missing or out of bounds",))
        readback_claims = tuple(value for value in readback_claims if value)
        if not readback_claims and not allow_delegate_output_reference and not allow_skill_view_output_references and not claimed_call_ids:
            return cls(status="failed", errors=("child readback claim missing or out of bounds",))

        used_tools: list[str] = []
        correlations: list[tuple[str, str, str, str, str]] = []
        outputs: list[tuple[str, str, str, int, str, str, str | None, bool | None]] = []
        skill_names_by_output: list[str | None] = []
        skill_view_full_by_output: list[bool | None] = []
        authenticated_payloads: list[tuple[str, str | None, str | None]] = []
        successful_terminal_indices: set[int] = set()
        seen_call_ids: set[str] = set()
        for record in records:
            if not isinstance(record, dict):
                return cls(status="failed", errors=("invalid host tool receipt",))
            tool = record.get("tool")
            call_id = record.get("tool_call_id")
            status = record.get("status")
            result_bytes = record.get("result_bytes")
            payload_hmac = record.get("result_hmac_sha256")
            json_payload_hmac = record.get("result_json_hmac_sha256")
            terminal_output_hmac = record.get("result_terminal_output_hmac_sha256")
            terminal_request_sha256 = record.get("terminal_request_sha256")
            terminal_exit_code = record.get("terminal_exit_code")
            delegate_result_status = record.get("delegate_result_status")
            skill_name = record.get("skill_name")
            skill_view_full = record.get("skill_view_full")
            parent_id = record.get("parent_session_id")
            child_id = record.get("child_session_id")
            run_id = record.get("run_id")
            record_hmac = record.get("receipt_hmac_sha256")
            identity_values = (tool, call_id, parent_id, child_id, run_id)
            if (
                any(not isinstance(value, str) or not value or len(value) > max_identity_chars for value in identity_values)
                or not isinstance(payload_hmac, str)
                or not re.fullmatch(r"[0-9a-f]{64}", payload_hmac or "")
                or (
                    json_payload_hmac is not None
                    and (
                        not isinstance(json_payload_hmac, str)
                        or not re.fullmatch(r"[0-9a-f]{64}", json_payload_hmac)
                    )
                )
                or (
                    terminal_output_hmac is not None
                    and (
                        tool != "terminal"
                        or not isinstance(terminal_output_hmac, str)
                        or not re.fullmatch(r"[0-9a-f]{64}", terminal_output_hmac)
                    )
                )
                or (
                    terminal_request_sha256 is not None or terminal_exit_code is not None
                ) and (
                    tool != "terminal" or terminal_exit_code != 0
                    or type(terminal_exit_code) is not int
                    or not isinstance(terminal_request_sha256, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", terminal_request_sha256)
                    or terminal_output_hmac is None
                )
                or (
                    delegate_result_status is not None
                    and delegate_result_status not in {"completed", "partial", "failed", "blocked", "retry", "timeout", "interrupted"}
                )
                or (
                    skill_name is not None
                    and (
                        tool != "skill_view"
                        or not isinstance(skill_name, str)
                        or not skill_name
                        or len(skill_name) > max_identity_chars
                        or skill_name != skill_name.casefold()
                        or "\\" in skill_name
                        or any(part in {"", ".", ".."} for part in skill_name.split("/"))
                    )
                )
                or (
                    skill_view_full is not None
                    and (tool != "skill_view" or type(skill_view_full) is not bool or skill_name is None)
                )
                or not isinstance(record_hmac, str)
                or not re.fullmatch(r"[0-9a-f]{64}", record_hmac or "")
                or type(result_bytes) is not int
                or result_bytes < 0
                or result_bytes > max_result_bytes
                or status != "ok"
                or parent_id != expected_parent_session_id
                or child_id != expected_child_session_id
                or run_id != expected_run_id
                or call_id in seen_call_ids
            ):
                return cls(status="failed", errors=("host receipt correlation or status invalid",))

            signed_fields = {
                "tool": tool,
                "tool_call_id": call_id,
                "status": status,
                "result_bytes": result_bytes,
                "result_hmac_sha256": payload_hmac,
                "parent_session_id": parent_id,
                "child_session_id": child_id,
                "run_id": run_id,
            }
            if json_payload_hmac is not None:
                signed_fields["result_json_hmac_sha256"] = json_payload_hmac
            if terminal_output_hmac is not None:
                signed_fields["result_terminal_output_hmac_sha256"] = terminal_output_hmac
            if terminal_request_sha256 is not None:
                signed_fields["terminal_request_sha256"] = terminal_request_sha256
                signed_fields["terminal_exit_code"] = terminal_exit_code
            if delegate_result_status is not None:
                signed_fields["delegate_result_status"] = delegate_result_status
            if skill_name is not None:
                signed_fields["skill_name"] = skill_name
            if skill_view_full is not None:
                signed_fields["skill_view_full"] = skill_view_full
            canonical = json.dumps(
                signed_fields, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            expected_tag = hmac.new(key, b"receipt:" + canonical, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected_tag, record_hmac):
                return cls(status="failed", errors=("host receipt authentication failed",))
            authenticated_payloads.append((payload_hmac, json_payload_hmac, terminal_output_hmac))
            if terminal_request_sha256 is not None and terminal_exit_code == 0:
                successful_terminal_indices.add(len(outputs))

            seen_call_ids.add(call_id)
            if tool not in used_tools:
                used_tools.append(tool)
            correlations.append((parent_id, child_id, run_id, tool, call_id))
            outputs.append((tool, call_id, status, result_bytes, payload_hmac, delegate_result_status or "", skill_name, skill_view_full))
            skill_names_by_output.append(skill_name)
            skill_view_full_by_output.append(skill_view_full)

        claim_output_matches: list[list[tuple[int, str]]] = []
        full_payload_matches: set[tuple[int, int]] = set()
        terminal_stdout_matches: set[tuple[int, int]] = set()
        for claim_index, readback_claim in enumerate(readback_claims):
            matches_for_claim: list[tuple[int, str]] = []
            for candidate in _readback_claim_candidates(readback_claim):
                readback_tag = hmac.new(
                    key, b"payload:" + candidate.encode("utf-8"), hashlib.sha256
                ).hexdigest()
                canonical_claim = _canonical_json_bytes(candidate)
                canonical_tag = (
                    hmac.new(key, b"payload-json:" + canonical_claim, hashlib.sha256).hexdigest()
                    if canonical_claim is not None
                    else None
                )
                terminal_tag = hmac.new(
                    key,
                    b"payload-terminal:" + candidate.replace("\r\n", "\n").encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()
                terminal_json_tags: list[str] = []
                if candidate.lstrip().startswith("{"):
                    try:
                        parsed = json.loads(candidate)
                    except (TypeError, ValueError, UnicodeError):
                        parsed = None
                    if (
                        isinstance(parsed, dict)
                        and isinstance(parsed.get("output"), str)
                        and parsed.get("exit_code", 0) == 0
                        and parsed.get("error") is None
                    ):
                        terminal_outputs = [parsed["output"]]
                        # Accept one extra JSON-string escaping layer only as a
                        # candidate; the authenticated terminal HMAC remains
                        # required below.
                        try:
                            single_unescaped = json.loads(
                                '"' + parsed["output"].replace('"', '\\"') + '"'
                            )
                        except (TypeError, ValueError, UnicodeError):
                            single_unescaped = None
                        if isinstance(single_unescaped, str) and single_unescaped != parsed["output"]:
                            terminal_outputs.append(single_unescaped)
                        for output in terminal_outputs:
                            try:
                                output_bytes = output.replace("\r\n", "\n").encode("utf-8")
                            except UnicodeEncodeError:
                                # A malformed alternate must not invalidate a
                                # valid original wrapper candidate.
                                continue
                            terminal_json_tags.append(
                                hmac.new(key, b"payload-terminal:" + output_bytes, hashlib.sha256).hexdigest()
                            )
                for output_index, (payload_hmac, json_payload_hmac, terminal_output_hmac) in enumerate(authenticated_payloads):
                    full_payload_match = (
                        hmac.compare_digest(readback_tag, payload_hmac)
                        or (
                            canonical_tag is not None
                            and json_payload_hmac is not None
                            and hmac.compare_digest(canonical_tag, json_payload_hmac)
                        )
                    )
                    if full_payload_match:
                        full_payload_matches.add((claim_index, output_index))
                    stdout_match = (
                        terminal_output_hmac is not None
                        and (
                            hmac.compare_digest(terminal_tag, terminal_output_hmac)
                            or any(hmac.compare_digest(tag, terminal_output_hmac) for tag in terminal_json_tags)
                        )
                    )
                    if stdout_match:
                        terminal_stdout_matches.add((claim_index, output_index))
                    if (
                        full_payload_match
                        or stdout_match
                    ):
                        pair = (output_index, candidate)
                        if pair not in matches_for_claim:
                            matches_for_claim.append(pair)
            claim_output_matches.append(matches_for_claim)

        assigned_outputs: dict[int, int] = {}
        assigned_candidates: dict[int, str] = {}

        def assign_claim(claim_index: int, visited_outputs: set[int]) -> bool:
            for output_index, candidate in claim_output_matches[claim_index]:
                if output_index in visited_outputs:
                    continue
                visited_outputs.add(output_index)
                previous_claim = assigned_outputs.get(output_index)
                if previous_claim is None or assign_claim(previous_claim, visited_outputs):
                    assigned_outputs[output_index] = claim_index
                    assigned_candidates[claim_index] = candidate
                    return True
            return False

        # Bounded bipartite matching prevents one signed host output from
        # satisfying multiple claims in a structured multi-output summary.
        for claim_index in sorted(range(len(readback_claims)), key=lambda index: len(claim_output_matches[index])):
            assign_claim(claim_index, set())
        if require_all_readbacks:
            matched_readback = bool(readback_claims) and len(assigned_candidates) == len(readback_claims)
            matched_readbacks = [assigned_candidates[index] for index in range(len(readback_claims)) if index in assigned_candidates]
            matched_output_indices = set(assigned_outputs)
        else:
            matched_readback = any(claim_output_matches)
            matched_readbacks = [
                matches[0][1] for matches in claim_output_matches if matches
            ]
            matched_output_indices = {
                matches[0][0] for matches in claim_output_matches if matches
            }
        matched_full_output_indices = (
            {index for index, claim in assigned_outputs.items()
             if (claim, index) in full_payload_matches}
            if require_all_readbacks else
            {matches[0][0] for claim, matches in enumerate(claim_output_matches)
             if matches and (claim, matches[0][0]) in full_payload_matches}
        )
        matched_terminal_stdout_indices = (
            {index for index, claim in assigned_outputs.items()
             if (claim, index) in terminal_stdout_matches}
            if require_all_readbacks else
            {matches[0][0] for claim, matches in enumerate(claim_output_matches)
             if matches and (claim, matches[0][0]) in terminal_stdout_matches}
        )
        verified_skill_views = {
            skill_names_by_output[index]
            for index in matched_output_indices
            if index < len(skill_names_by_output)
            and outputs[index][0] == "skill_view"
            and skill_names_by_output[index] is not None
        }
        delegate_output_reference = (
            allow_delegate_output_reference
            and not readback_claims
            and any(
                tool == "delegate_task"
                and status == "ok"
                and size > 0
                and delegate_status == "completed"
                for tool, _call, status, size, _digest, delegate_status, _skill_name, _full in outputs
            )
        )
        skill_view_references: list[dict[str, Any]] = []
        expected_skill_names = tuple(dict.fromkeys(
            value for value in allow_skill_view_output_references
            if isinstance(value, str) and value
        ))
        # Validate skill view outputs independently of verbatim readback claims:
        # Host confirms matching skill name, full read (> 1200 bytes and full),
        # executed in this task/run, status ok, and valid HMAC.
        if entry_status == "completed" and expected_skill_names:
            for skill_name in expected_skill_names:
                matches = [
                    (index, output)
                    for index, output in enumerate(outputs)
                    if output[0] == "skill_view"
                    and output[2] == "ok"
                    and output[3] > SKILL_VIEW_REFERENCE_MIN_BYTES
                    and skill_names_by_output[index] == skill_name
                    and skill_view_full_by_output[index] is True
                ]
                if len(matches) == 1:
                    _index, (tool, call_id, _status, result_bytes, payload_hmac, _delegate_status, _signed_skill_name, _full) = matches[0]
                    skill_view_references.append((tool, call_id, skill_name, result_bytes, payload_hmac))
                    verified_skill_views.add(skill_name)
        required_skill_names = set(expected_skill_names)
        has_skill_reference_evidence = bool(required_skill_names) and required_skill_names.issubset(verified_skill_views)

        allowed_reference_tools = (
            HOST_REFERENCE_TOOLS | {"read_file"}
            if allow_read_file_references
            else HOST_REFERENCE_TOOLS
        )
        web_references: list[tuple[str, str, int, str]] = []
        host_verified_provenance = False
        unresolved_web_references: list[str] = []
        if claimed_call_ids:
            if len(claimed_call_ids) != len(set(claimed_call_ids)):
                unresolved_web_references.append("repeated tool call reference in claims")
            outputs_by_call_id = {output[1]: output for output in outputs}
            for cid in claimed_call_ids:
                if cid not in outputs_by_call_id:
                    unresolved_web_references.append(f"tool call id {cid} not found in host records")
                    continue
                out_tool, out_cid, out_status, out_bytes, out_hmac, _del_status, _sname, _sfull = outputs_by_call_id[cid]
                # Terminal IDs are *redundant* only alongside authenticated
                # readback of that very call. Stdout-only readback needs the
                # host-signed success/request binding issued by the host
                # receipt builder; a reference alone never grants provenance.
                if out_tool == "terminal" and out_status == "ok":
                    terminal_index = next(
                        (index for index, output in enumerate(outputs) if output[1] == cid), None
                    )
                    if terminal_index in matched_full_output_indices:
                        continue
                    if (terminal_index in successful_terminal_indices
                            and terminal_index in matched_terminal_stdout_indices):
                        continue
                if out_tool not in allowed_reference_tools:
                    unresolved_web_references.append(f"tool {out_tool} does not support host-mediated reference resolution")
                    continue
                if out_status != "ok":
                    unresolved_web_references.append(f"tool call {cid} status is not ok")
                    continue
                web_references.append((out_tool, out_cid, out_bytes, out_hmac))
            if web_references and not unresolved_web_references:
                host_verified_provenance = True

        has_web_provenance_evidence = host_verified_provenance and not unresolved_web_references
        verified_evidence = matched_readback or delegate_output_reference or has_skill_reference_evidence or has_web_provenance_evidence
        reported_readbacks = tuple(matched_readbacks) or (readback_claims[:1] if readback_claims else ())

        unresolved_list: list[str] = []
        if not verified_evidence:
            unresolved_list.append("readback claim does not exactly match a host-observed output")
        if unresolved_web_references:
            unresolved_list.extend(unresolved_web_references)

        if entry_status != "completed":
            return cls(
                status="failed",
                errors=("child execution did not complete",),
                used_tools=tuple(used_tools),
                readback=reported_readbacks,
                correlation=tuple(correlations),
                host_observed_outputs=tuple(outputs),
                verified_skill_views=tuple(sorted(verified_skill_views)),
                host_verified_provenance=host_verified_provenance,
                web_output_references=tuple(web_references),
            )
        return cls(
            status="completed",
            used_tools=tuple(used_tools),
            readback=reported_readbacks,
            unresolved=tuple(unresolved_list),
            correlation=tuple(correlations),
            host_observed_outputs=tuple(outputs),
            host_output_references=tuple(skill_view_references),
            web_output_references=tuple(web_references),
            verified_skill_views=tuple(sorted(verified_skill_views)),
            evidence_mode="host_output_reference" if (skill_view_references or web_references) else None,
            readback_matches_host_output=matched_readback,
            host_verified_provenance=host_verified_provenance,
        )

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("claims", "used_tools", "artifacts", "readback", "errors", "unresolved"):
            data[key] = list(data[key])
        if data["host_receipt_diagnostic"] is None:
            data.pop("host_receipt_diagnostic")
        if data["evidence_mode"] is None:
            data.pop("evidence_mode")
        if not data["host_output_references"]:
            data.pop("host_output_references")
        if not data["verified_skill_views"]:
            data.pop("verified_skill_views")
        if self.host_verified_provenance:
            data["host_verified_provenance"] = True
        if self.web_output_references:
            data["web_output_references"] = [
                {
                    "tool": tool,
                    "tool_call_id": call_id,
                    "result_bytes": result_bytes,
                    "result_hmac_sha256": payload_hmac,
                }
                for tool, call_id, result_bytes, payload_hmac in self.web_output_references
            ]
        data["correlation"] = [
            {
                "parent_session_id": parent_id,
                "child_session_id": child_id,
                "run_id": run_id,
                "tool": tool,
                "tool_call_id": call_id,
            }
            for parent_id, child_id, run_id, tool, call_id in self.correlation
        ]
        data["host_observed_outputs"] = [
            {
                "tool": tool,
                "tool_call_id": call_id,
                "status": status,
                "result_bytes": result_bytes,
                "result_hmac_sha256": payload_hmac,
                **({"delegate_result_status": delegate_result_status} if delegate_result_status else {}),
                **({"skill_name": skill_name} if skill_name else {}),
                **({"skill_view_full": skill_view_full} if skill_view_full is not None else {}),
            }
            for tool, call_id, status, result_bytes, payload_hmac, delegate_result_status, skill_name, skill_view_full in self.host_observed_outputs
        ]
        data["host_output_references"] = [
            {
                "tool": tool,
                "tool_call_id": call_id,
                "skill_name": skill_name,
                "result_bytes": result_bytes,
                "result_hmac_sha256": payload_hmac,
            }
            for tool, call_id, skill_name, result_bytes, payload_hmac in self.host_output_references
        ]
        data["verified_skill_views"] = list(self.verified_skill_views)
        return data


def turn_frame_schema(*, max_depth: int = DEFAULT_WORKPLAN_DEPTH) -> dict[str, Any]:
    if type(max_depth) is not int or max_depth <= 0 or max_depth > MAX_WORKPLAN_ITEMS:
        raise ValueError("max_depth must be a positive signed 64-bit integer")
    supported_depth = max_depth
    return {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "dialogue_act": {"type": "string", "enum": sorted(DIALOGUE_ACTS)},
        "task_kind": {"type": "string", "enum": sorted(TASK_KINDS)},
        "objective": {"type": "string", "maxLength": 700},
        "topic": {"type": "string", "maxLength": 220},
        "referent": {"type": "string", "maxLength": 500},
        "source_needs": {"type": "array", "items": {"type": "string", "enum": sorted(SOURCES)}, "maxItems": 4},
        "capabilities": {"type": "array", "items": {"type": "string", "enum": sorted(CAPABILITIES)}, "maxItems": 12},
        "side_effect": {"type": "string", "enum": sorted(SIDE_EFFECTS)},
        "complexity": {"type": "string", "enum": sorted(COMPLEXITIES)},
        "delegation_depth": {"type": "integer", "minimum": 0, "maximum": supported_depth},
        "requires_delegation": {"type": "boolean"},
        # Providers sometimes emit 1.01 for a probability. Validation must
        # not discard an otherwise useful semantic classification; from_mapping
        # clamps the value into the real [0, 1] runtime range.
        "confidence": {"type": "number"},
        "response_brief": {"type": "string", "maxLength": 700},
    },
    "required": [
        "dialogue_act",
        "task_kind",
        "objective",
        "topic",
        "referent",
        "source_needs",
        "capabilities",
        "side_effect",
        "complexity",
        "delegation_depth",
        "requires_delegation",
        "confidence",
        "response_brief",
    ],
    }


TURN_FRAME_SCHEMA: dict[str, Any] = turn_frame_schema()


@dataclass(frozen=True)
class TurnFrame:
    dialogue_act: str = "chat"
    task_kind: str = "none"
    objective: str = "Prowadź naturalną rozmowę i odpowiedz na aktualną wiadomość."
    topic: str = ""
    referent: str = ""
    source_needs: tuple[str, ...] = field(default_factory=tuple)
    capabilities: tuple[str, ...] = field(default_factory=tuple)
    side_effect: str = "none"
    complexity: str = "trivial"
    delegation_depth: int = 0
    requires_delegation: bool = False
    confidence: float = 0.0
    response_brief: str = "Odpowiedz naturalnie po polsku i nie udawaj wykonania pracy."

    @classmethod
    def from_mapping(
        cls,
        raw: Any,
        fallback: "TurnFrame",
        *,
        max_depth: int = DEFAULT_WORKPLAN_DEPTH,
    ) -> "TurnFrame":
        if not isinstance(raw, dict):
            return fallback

        def enum(name: str, allowed: set[str], default: str) -> str:
            value = str(raw.get(name, default) or default).strip()
            return value if value in allowed else default

        def text(name: str, default: str, limit: int) -> str:
            value = str(raw.get(name, default) or default).strip()
            return value[:limit] if value else default

        sources = raw.get("source_needs", fallback.source_needs)
        if not isinstance(sources, (list, tuple)):
            sources = fallback.source_needs
        normalized_sources = tuple(dict.fromkeys(str(item).strip() for item in sources if str(item).strip() in SOURCES))
        raw_capabilities = raw.get("capabilities", fallback.capabilities)
        if not isinstance(raw_capabilities, (list, tuple)):
            raw_capabilities = fallback.capabilities
        normalized_capabilities = tuple(
            dict.fromkeys(
                str(item).strip()
                for item in raw_capabilities
                if str(item).strip() in CAPABILITIES
            )
        )
        if not normalized_capabilities:
            normalized_capabilities = tuple(
                source for source in normalized_sources if source in CAPABILITIES
            )
        try:
            confidence = max(0.0, min(1.0, float(raw.get("confidence", fallback.confidence))))
        except (TypeError, ValueError):
            confidence = fallback.confidence
        try:
            depth = int(raw.get("delegation_depth", fallback.delegation_depth))
        except (TypeError, ValueError):
            depth = fallback.delegation_depth
        if type(max_depth) is not int or max_depth <= 0 or max_depth > MAX_WORKPLAN_ITEMS:
            raise ValueError("max_depth must be a positive signed 64-bit integer")
        depth = min(max_depth, max(0, depth))
        requires = bool(raw.get("requires_delegation", fallback.requires_delegation))
        task_kind = enum("task_kind", TASK_KINDS, fallback.task_kind)
        side_effect = enum("side_effect", SIDE_EFFECTS, fallback.side_effect)
        if task_kind == "none" or side_effect == "none":
            requires = False
            depth = 0
        elif requires:
            depth = max(1, depth)
        return cls(
            dialogue_act=enum("dialogue_act", DIALOGUE_ACTS, fallback.dialogue_act),
            task_kind=task_kind,
            objective=text("objective", fallback.objective, 700),
            topic=text("topic", fallback.topic, 220),
            referent=text("referent", fallback.referent, 500),
            source_needs=normalized_sources,
            capabilities=normalized_capabilities,
            side_effect=side_effect,
            complexity=enum("complexity", COMPLEXITIES, fallback.complexity),
            delegation_depth=depth,
            requires_delegation=requires,
            confidence=confidence,
            response_brief=text("response_brief", fallback.response_brief, 700),
        )

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source_needs"] = list(self.source_needs)
        return data


def history_excerpt(messages: Iterable[Any], limit: int = 6, char_limit: int = 3600) -> list[dict[str, str]]:
    """Return recent human-readable turns without tool dumps or system text."""
    result: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role not in {"user", "assistant"}:
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        content = re.sub(r"\s+", " ", content).strip()
        if content:
            result.append({"role": role, "content": content[:900]})
    result = result[-limit:]
    total = 0
    clipped: list[dict[str, str]] = []
    for item in reversed(result):
        if total >= char_limit:
            break
        room = char_limit - total
        text = item["content"][:room]
        clipped.append({"role": item["role"], "content": text})
        total += len(text)
    return list(reversed(clipped))


def conservative_fallback(user_message: str, prior: TurnFrame | None = None) -> TurnFrame:
    """Fail closed into neutral conversation when no main-authored plan exists.

    Production routing does not inspect the user text here.  Main owns the
    semantic decision; this fallback is retained only for compatibility with
    callers that need a safe, non-executing frame.
    """
    text = re.sub(r"\s+", " ", user_message or "").strip()
    return TurnFrame(
        dialogue_act="information_request" if text.endswith("?") else "chat",
        objective="Odpowiedz naturalnie; bez main-authored WorkPlan nie uruchamiaj pracy narzędziowej.",
        topic=prior.topic if prior else "",
        referent=prior.objective if prior else "",
        confidence=0.0,
    )
