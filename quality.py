"""Small deterministic output hygiene for the Alfons orchestrator plugin."""

from __future__ import annotations

import re
import unicodedata
from typing import Any


_TERMINAL_SENTENCE = re.compile(r"[.!?\u2026](?:[\"'\u201d)\]]*)\s*$")
_COMPLETE_LINK_TAIL = re.compile(r"\]\([^\s)]+\)\s*$")
_BROKEN_LINK_TAIL = re.compile(r"(?:\[[^\]]*\]\([^)\r\n]*|\[[^\]\r\n]*)$")


def is_terminal_response(text: str) -> bool:
    """Check if the text ends in a terminal sentence punctuation mark or a complete Markdown link."""
    val = (text or "").strip()
    if not val:
        return True
    return bool(_TERMINAL_SENTENCE.search(val) or _COMPLETE_LINK_TAIL.search(val))


_STATUS_ONLY = re.compile(r"^(?:alfons,\s*)?(?:pass|partial|blocked|failed|done|ok|nie|tak)[.!\s]*$", re.I)
_CAPABILITY_REFUSAL = re.compile(r"\b(?:nie mogę|nie jestem w stanie|nie potrafię)\b", re.I)


def _normalized(value: str) -> str:
    value = re.sub(r"^alfons\s*,\s*", "", value.strip(), flags=re.I)
    return re.sub(r"[^\wąćęłńóśźż]+", " ", value.lower()).strip()


def dedupe_response(text: str) -> str:
    """Remove accidental repeated paragraphs/sentences while preserving meaning."""
    raw = re.sub(r"(?<=[.!?])(?=Alfons\s*,)", " ", (text or "").strip(), flags=re.I)
    if not raw:
        return raw
    kept_paragraphs: list[str] = []
    seen_paragraphs: set[str] = set()
    for paragraph in re.split(r"\n\s*\n", raw):
        clean = paragraph.strip()
        key = _normalized(clean)
        if not clean or (key and key in seen_paragraphs):
            continue
        if key:
            seen_paragraphs.add(key)
        kept_paragraphs.append(clean)
    compact = "\n\n".join(kept_paragraphs)

    pieces = re.split(r"(?<=[.!?])\s+", compact)
    kept_sentences: list[str] = []
    seen_sentences: set[str] = set()
    for sentence in pieces:
        clean = sentence.strip()
        key = _normalized(clean)
        if key and key in seen_sentences:
            continue
        kept_sentences.append(clean)
        if key:
            seen_sentences.add(key)
    return " ".join(part for part in kept_sentences if part).strip()


def with_alfons_prefix(text: str) -> str:
    value = re.sub(r"^(?:Alfons,\s*)+", "", (text or "").strip(), flags=re.I)
    return f"Alfons, {value}" if value else "Alfons, nie mam jeszcze wiarygodnej odpowiedzi."


def _fold_output_request(user_message: str) -> str:
    folded = unicodedata.normalize("NFKD", str(user_message or "").casefold())
    return "".join(c for c in folded if not unicodedata.combining(c)).replace("ł", "l")


def requests_exact_output(user_message: str) -> bool:
    """Recognize explicit output-format requests, not mere brevity requests."""
    folded = _fold_output_request(user_message)
    # Only output-oriented imperatives, and only an explicit literal/format
    # restriction. In particular, "only read the file" is not an output rule.
    return bool(re.search(
        r"(?<!nie )(?<!not )\b(?:podaj|zwroc|wypisz|odpowiedz|napisz|return|output|reply|respond|answer|print)\s+"
        r"(?:(?:with|using)\s+)?"
        r"(?:(?:tylko|wylacznie|jedynie|only|just)\s+"
        r"(?:(?:the|a|valid|raw|exact|full|pelna|pelny|dokladna|dokladny|surowy)\s+)*"
        r"(?:nazw[ea]\s+pliku|sciezk[ea]|identyfikator|kod|wynik|liczbe|json|csv|xml|"
        r"filename|file\s+name|path|identifier|code|literal|string|token|number|json|csv|xml)\b"
        r"|(?:dokladnie|exactly|doslownie|verbatim)\s+)",
        folded,
    ))


def requests_no_greeting(user_message: str) -> bool:
    """Recognize an explicit current-turn greeting restriction, not a topic."""
    return bool(re.search(
        r"(?:^|[.!?;,:]\s*|\n\s*)"
        r"(?:(?:odpowiedz|napisz|reply|respond|answer)\s+)?"
        r"(?:bez\s+powitania|no\s+greeting|without\s+(?:a\s+)?greeting)"
        r"(?=\s*(?:[.!?;,:]|\n|$))",
        _fold_output_request(user_message),
    ))


def preserve_exact_output(text: str, user_message: str) -> str:
    """Remove only the default greeting, unless explicitly requested itself."""
    value = str(text or "")
    if requests_no_greeting(user_message) or "alfons," not in str(user_message or "").casefold():
        value = re.sub(r"^(?:Alfons, )+", "", value, count=1, flags=re.I)
    return value


def complete_response(text: str) -> str:
    """Never expose a provider-truncated fragment as a finished answer.

    Preserves complete Markdown links at the end of responses even without trailing punctuation.
    When trimming truly incomplete trailing text, ignores dots inside URLs.
    When the response ends with a genuinely broken/truncated Markdown link, strips only the broken fragment.
    """
    value = (text or "").strip()
    if not value:
        return value

    broken_link = _BROKEN_LINK_TAIL.search(value)
    if broken_link:
        value = value[:broken_link.start()]
        value = re.sub(r"[\s·,–-]+$", "", value).strip()
        if not value:
            return ""

    if is_terminal_response(value):
        return value

    protected_spans: list[tuple[int, int]] = []
    for m in re.finditer(r"\[[^\]]+\]\(([^\s)]+)\)", value):
        protected_spans.append((m.start(1), m.end(1)))
    for m in re.finditer(r"https?://[^\s)\]]+", value):
        protected_spans.append((m.start(), m.end()))

    def in_url(pos: int) -> bool:
        return any(s <= pos < e for s, e in protected_spans)

    boundaries = [m.end() for m in re.finditer(r"\[[^\]]+\]\([^\s)]+\)", value)]
    for m in re.finditer(r"[.!?\u2026](?:[\"'\u201d)\]]*)(?=\s|$)", value):
        if not in_url(m.start()):
            boundaries.append(m.end())

    if not boundaries:
        return value

    boundaries.sort()
    return value[:boundaries[-1]].rstrip()


def remove_internal_process_leaks(text: str, *, preserve_whitespace: bool = False) -> str:
    """Hide execution plumbing while leaving the evidence claim intact."""
    pattern = re.compile(
        r"\s*[–-]\s*informacja[^.]*\b(?:delegowan\w*|worker\w*|subagent\w*)[^.]*\.",
        re.I,
    )
    filtered = pattern.sub(".", text or "")
    return filtered if preserve_whitespace else filtered.strip()


def response_needs_repair(frame: Any, response: str, evidence: list[dict[str, Any]] | None = None) -> bool:
    body = re.sub(r"^Alfons,\s*", "", (response or "").strip(), flags=re.I)
    if not body:
        return True
    if _STATUS_ONLY.match(response or ""):
        return True
    act = getattr(frame, "dialogue_act", "chat")
    if act == "capability" and _CAPABILITY_REFUSAL.search(body):
        return True
    if act in {"capability", "followup", "meta_correction", "information_request"} and len(body) < 42:
        return True
    if getattr(frame, "requires_delegation", False):
        if not evidence:
            return True
        if len(body) < 55:
            return True
    if not is_terminal_response(body):
        return True
    return dedupe_response(response) != (response or "").strip()


def evidence_summary(events: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for event in events[-6:]:
        tool = str(event.get("tool") or "narzędzie")
        status = str(event.get("status") or "ok")
        result = str(event.get("summary") or "").strip()
        if result:
            lines.append(f"{tool} ({status}): {result[:320]}")
    return "\n".join(lines)


def prune_rejected_plan_context(context_text: str) -> str:
    """Replace rejected WorkPlan JSON blocks with 1-line summaries.
    
    When a WorkPlan is rejected, its full JSON (often 3000+ tokens) stays in
    the conversation context, poisoning subsequent attempts. This function
    replaces those blocks with concise error summaries.
    """
    import json as _json
    
    # Pattern: find JSON blocks that contain "status": "retry" or "status": "blocked"
    # followed by "reason": "invalid_work_plan" or similar
    pattern = re.compile(
        r'\{[^{}]*"status"\s*:\s*"(?:retry|blocked)"[^{}]*"reason"\s*:\s*"(?:invalid_work_plan|work_plan_validation_exhausted|invalid_nested_work_plan)"[^{}]*\}',
        re.DOTALL,
    )
    
    def _make_summary(match: re.Match) -> str:
        try:
            data = _json.loads(match.group(0))
            error = str(data.get("error", "nieznany błąd"))[:200]
            return f"[System: Poprzedni plan odrzucony — {error}. Skoryguj TYLKO wskazane pole.]"
        except (ValueError, TypeError):
            return "[System: Poprzedni plan odrzucony. Skoryguj plan zgodnie z walidatorem.]"
    
    return pattern.sub(_make_summary, context_text)

