"""Private host timing envelopes; never accept model-provided scheduling claims."""
import hashlib
import hmac
import json
import secrets
import time


def _bytes(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def verify(envelope, key, expected):
    if not isinstance(envelope, dict) or set(envelope) != {"record", "hmac"}:
        return None
    record = envelope["record"]
    if not isinstance(key, bytes) or len(key) != 32 or not isinstance(record, dict):
        return None
    if set(record) != set(expected) | {"start_ns", "end_ns"}:
        return None
    if any(record.get(k) != v or not isinstance(v, str) or not v for k, v in expected.items()):
        return None
    start, end = record.get("start_ns"), record.get("end_ns")
    if type(start) is not int or type(end) is not int or not 0 <= start <= end:
        return None
    signature = envelope.get("hmac")
    if not isinstance(signature, str) or not hmac.compare_digest(
        signature, hmac.new(key, b"host-timing-v1:" + _bytes(record), hashlib.sha256).hexdigest()
    ):
        return None
    return dict(record, host_verified=True)


def wrap_runner(runner, *, parent_id, plan_id, attempt):
    """One key/clock domain per host batch; key is retained only in this closure."""
    key, clock = secrets.token_bytes(32), secrets.token_hex(16)

    def run(index, goal, child, parent, **kwargs):
        expected = {
            "origin": "alfons-host-runner-v1",
            "clock_domain": clock,
            "parent_session_id": parent_id,
            "child_session_id": getattr(child, "session_id", None),
            "run_id": getattr(child, "_host_delegation_run_id", None),
            "plan_id": plan_id,
            "attempt": str(attempt),
            "task_index": str(index),
        }
        start = time.monotonic_ns()
        result = runner(index, goal, child, parent, **kwargs)
        end = time.monotonic_ns()
        if not isinstance(result, dict):
            return result
        result = dict(result)
        # Discard any preexisting/model-supplied field, including on legacy results.
        result.pop("host_execution_timing", None)
        record = dict(expected, start_ns=start, end_ns=end)
        envelope = {"record": record, "hmac": hmac.new(
            key, b"host-timing-v1:" + _bytes(record), hashlib.sha256
        ).hexdigest()}
        timing = verify(envelope, key, expected)
        if timing is not None:
            result["host_execution_timing"] = timing
        return result
    return run


def overlap(left, right):
    """Return unknown for absent, unverified, or incomparable host intervals."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        return None
    if left.get("host_verified") is not True or right.get("host_verified") is not True:
        return None
    for name in ("origin", "clock_domain", "parent_session_id", "plan_id", "attempt"):
        if not left.get(name) or left.get(name) != right.get(name):
            return None
    if left.get("child_session_id") == right.get("child_session_id"):
        return None
    for record in (left, right):
        if type(record.get("start_ns")) is not int or type(record.get("end_ns")) is not int:
            return None
        if not 0 <= record["start_ns"] <= record["end_ns"]:
            return None
    return max(left["start_ns"], right["start_ns"]) < min(left["end_ns"], right["end_ns"])
