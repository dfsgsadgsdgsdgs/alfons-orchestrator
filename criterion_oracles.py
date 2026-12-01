"""Bounded, deterministic predicates over authenticated host observations.

Only goal-owned contracts select an oracle. No generated code, filesystem
access, arbitrary expressions, model verdicts, or self-reported test status.
These predicates establish observed text properties, not artifact provenance,
functional correctness, or ongoing state after the observation.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
import re
from typing import Optional


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError("nonfinite JSON number")


def strict_json(text):
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant,
                      parse_float=Decimal)


def _scalar(value):
    if type(value) is Decimal:
        # Exact decimal arithmetic without binary-float rounding or context
        # dependent Decimal.normalize(). Preserve number-vs-string/int type.
        if not value.is_finite():
            return None
        sign, digits, exponent = value.as_tuple()
        if not any(digits):
            return "decimal:0"
        digits = list(digits)
        while digits[-1] == 0:
            digits.pop()
            exponent += 1
        return f"decimal:{sign}:{''.join(map(str, digits))}:{exponent}"
    if type(value) not in (str, int, bool, type(None)):
        return None
    # Serialized form distinguishes bool/int and int/float, rejects nonfinite.
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _pointer_tokens(pointer):
    if not isinstance(pointer, str) or len(pointer) > 512:
        return None
    if pointer == "":
        return ()
    if not pointer.startswith("/") or re.search(r"~(?![01])", pointer):
        return None
    tokens = tuple(part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/"))
    return tokens if len(tokens) <= 32 else None


@dataclass(frozen=True)
class ArtifactCriterion:
    kind: str
    path: str
    expected: str
    pointer: tuple[str, ...] = ()

    def matches(self, observation):
        if observation.path != self.path:
            return False
        if self.kind == "file_readback":
            return observation.sha256 == self.expected
        body = observation.normalized_text
        if not isinstance(body, str) or len(body) > 16384:
            return False
        try:
            if hashlib.sha256(body.encode("utf-8")).hexdigest() != observation.sha256:
                return False
            if self.kind == "file_text_contains":
                return self.expected in body
            if self.kind == "file_json_value":
                value = strict_json(body)
                for token in self.pointer:
                    if type(value) is dict and token in value:
                        value = value[token]
                    elif type(value) is list and re.fullmatch(r"0|[1-9][0-9]{0,5}", token):
                        index = int(token)
                        if index >= len(value):
                            return False
                        value = value[index]
                    else:
                        return False
                return _scalar(value) == self.expected
        except (ValueError, TypeError, RecursionError, UnicodeError, OverflowError, InvalidOperation):
            return False
        return False


@dataclass(frozen=True)
class TerminalCriterion:
    """One exact foreground invocation, not a claim about functional correctness."""
    kind: str
    command: str
    workdir: str
    expected: int = 0


def terminal_command_is_bounded(command):
    # Evidence selection only, NOT a command authorization or a shell sandbox.
    # No chains, redirections, substitutions, inline code, globbing, env
    # assignment, arbitrary script text, or hidden multiline commands.
    return (isinstance(command, str) and 1 <= len(command) <= 512
            and command == command.strip()
            and re.fullmatch(r"[A-Za-z0-9_./: -]+", command) is not None
            and not re.search(r"(?:^| )-(?:c|e|Command|EncodedCommand)", command, re.I)
            and not re.search(r"(?:^| )--(?:eval|exec|command)(?: |$)", command, re.I))


def _natural_contract(text):
    """Recognize entire explicit clauses, never extract a weaker subclause.

    The quoted literals are authored goal data, not model-selected tests.
    Unsupported prose (including conjunctions or fuzzy success conditions)
    has no mechanically decidable contract.
    """
    forms = (
        (r"(?:The )?[Cc]ommand `([^`\r\n]+)` in `([^`\r\n]+)` exits with code 0\.?", "terminal_exit"),
        (r"[Pp]olecenie `([^`\r\n]+)` w katalogu `([^`\r\n]+)` kończy się kodem 0\.?", "terminal_exit"),
        (r"(?:The )?[Ff]ile `([^`\r\n]+)` contains the exact text `([^`\r\n]+)`\.?", "file_text_contains"),
        (r"[Pp]lik `([^`\r\n]+)` zawiera dokładny tekst `([^`\r\n]+)`\.?", "file_text_contains"),
        (r"(?:The )?JSON value at `([^`\r\n]*)` in `([^`\r\n]+)` equals `([^`\r\n]+)`\.?", "file_json_value"),
        (r"Wartość JSON pod `([^`\r\n]*)` w pliku `([^`\r\n]+)` jest równa `([^`\r\n]+)`\.?", "file_json_value"),
    )
    for pattern, kind in forms:
        match = re.fullmatch(pattern, text)
        if not match:
            continue
        parts = match.groups()
        if kind == "terminal_exit":
            return {"type": kind, "command": parts[0], "workdir": parts[1], "exit_code": 0}
        if kind == "file_text_contains":
            return {"type": kind, "path": parts[0], "text": parts[1]}
        return {"type": kind, "pointer": parts[0], "path": parts[1], "equals": strict_json(parts[2])}
    return None


def parse_proof_criterion(text, normalize_path):
    """Parse an exact structured contract or a whole bounded natural clause."""
    if not isinstance(text, str) or len(text) > 8192:
        return None
    try:
        if text.startswith("{"):
            obj = strict_json(text)
        else:
            obj = _natural_contract(text)
        if not isinstance(obj, dict):
            return None
        if obj.get("type") == "terminal_exit":
            if set(obj) != {"type", "command", "workdir", "exit_code"}:
                return None
            cwd = normalize_path(obj["workdir"])
            if (cwd is None or not terminal_command_is_bounded(obj["command"])
                    or type(obj["exit_code"]) is not int or obj["exit_code"] != 0):
                return None
            return TerminalCriterion("terminal_exit", obj["command"], cwd)
        return _parse_artifact_object(obj, normalize_path)
    except (TypeError, ValueError, RecursionError, UnicodeError, OverflowError, InvalidOperation):
        return None


def parse_artifact_criterion(text, normalize_path) -> Optional[ArtifactCriterion]:
    if not isinstance(text, str) or len(text) > 8192:
        return None
    try:
        obj = strict_json(text)
        return _parse_artifact_object(obj, normalize_path)
    except (TypeError, ValueError, RecursionError, UnicodeError, OverflowError, InvalidOperation):
        return None


def _parse_artifact_object(obj, normalize_path):
    try:
        if not isinstance(obj, dict):
            return None
        path = normalize_path(obj.get("path"))
        if path is None:
            return None
        kind = obj.get("type")
        if kind == "file_readback" and set(obj) == {"type", "path", "sha256"}:
            digest = obj["sha256"]
            if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
                return ArtifactCriterion(kind, path, digest)
        elif kind == "file_text_contains" and set(obj) == {"type", "path", "text"}:
            expected = obj["text"]
            if isinstance(expected, str) and 1 <= len(expected) <= 1024 and expected.strip():
                expected.encode("utf-8")
                return ArtifactCriterion(kind, path, expected)
        elif kind == "file_json_value" and set(obj) == {"type", "path", "pointer", "equals"}:
            pointer = _pointer_tokens(obj["pointer"])
            expected = _scalar(obj["equals"])
            if pointer is not None and expected is not None and len(expected) <= 2048:
                return ArtifactCriterion(kind, path, expected, pointer)
    except (TypeError, ValueError, RecursionError, UnicodeError, OverflowError, InvalidOperation):
        return None
    return None
