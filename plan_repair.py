"""4-tier WorkPlan repair pipeline for Alfons orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
import copy
import itertools
import json
import re
from typing import Any
from collections import defaultdict, deque

try:
    from .turn_frame import WorkPlan, WorkItem, CAPABILITIES, SIDE_EFFECTS, ROLE_CONTRACTS, CAPABILITY_ALIASES
except ImportError:
    from turn_frame import WorkPlan, WorkItem, CAPABILITIES, SIDE_EFFECTS, ROLE_CONTRACTS, CAPABILITY_ALIASES

_ROLE_ALIASES = {
    "research": "researcher",
    "code": "coder",
    "verify": "verifier",
    "debug": "debugger",
    "review": "reviewer",
}

__all__ = ["PlanRepairPipeline", "RepairResult"]


@dataclass
class RepairResult:
    success: bool
    repaired_plan: dict | None
    tier_applied: int
    repairs_log: list[str]
    surgical_prompt: str | None
    original_error: str


class PlanRepairPipeline:
    """4-tier WorkPlan repair pipeline:
    Tier 1: Syntax Fix (JSON syntax repair)
    Tier 2: Schema Normalization (defaults, types, aliases, capability filtering)
    Tier 3: DAG Heal (item_id generation, cycle removal with max edges kept, dangling reference removal)
    Tier 4: Surgical Feedback (RFC 6902 JSON Patch prompt generation for unrepairable errors)
    """

    def repair(self, raw_plan: dict | str, validation_error: str) -> RepairResult:
        """Próbuje naprawić plan 4-warstwowo."""
        repairs_log: list[str] = []
        tiers_applied: set[int] = set()

        plan_dict: dict | None = None

        # ---------------------------------------------------------
        # TIER 1: Syntax Fix
        # ---------------------------------------------------------
        if isinstance(raw_plan, str):
            plan_dict, tier1_log, syntax_err = self._tier1_syntax_fix(raw_plan)
            repairs_log.extend(tier1_log)
            if plan_dict is None:
                # Syntax cannot be fixed by Tier 1 -> Tier 4 surgical feedback
                patch = [
                    {
                        "op": "replace",
                        "path": "/",
                        "value": "<valid JSON WorkPlan object>",
                        "reason": f"Syntax error cannot be automatically repaired: {syntax_err}",
                    }
                ]
                snippet = raw_plan[:500] + ("..." if len(raw_plan) > 500 else "")
                surgical_prompt = self._format_surgical_prompt(
                    validation_error=validation_error or str(syntax_err),
                    corrupted_snippet={"raw_input_snippet": snippet},
                    patches=patch,
                )
                return RepairResult(
                    success=False,
                    repaired_plan=None,
                    tier_applied=4,
                    repairs_log=repairs_log,
                    surgical_prompt=surgical_prompt,
                    original_error=validation_error or str(syntax_err),
                )
            if tier1_log:
                tiers_applied.add(1)
        elif isinstance(raw_plan, dict):
            plan_dict = copy.deepcopy(raw_plan)
        else:
            patch = [
                {
                    "op": "replace",
                    "path": "/",
                    "value": "<dict WorkPlan>",
                    "reason": f"Expected dict or JSON str, got {type(raw_plan).__name__}",
                }
            ]
            surgical_prompt = self._format_surgical_prompt(
                validation_error=validation_error,
                corrupted_snippet={"input_type": type(raw_plan).__name__},
                patches=patch,
            )
            return RepairResult(
                success=False,
                repaired_plan=None,
                tier_applied=4,
                repairs_log=repairs_log,
                surgical_prompt=surgical_prompt,
                original_error=validation_error,
            )

        # ---------------------------------------------------------
        # TIER 2: Schema Normalization
        # ---------------------------------------------------------
        plan_dict, tier2_log = self._tier2_schema_normalization(plan_dict)
        if tier2_log:
            repairs_log.extend(tier2_log)
            tiers_applied.add(2)

        # ---------------------------------------------------------
        # TIER 3: DAG Heal
        # ---------------------------------------------------------
        plan_dict, tier3_log = self._tier3_dag_heal(plan_dict)
        if tier3_log:
            repairs_log.extend(tier3_log)
            tiers_applied.add(3)

        # After DAG Heal, ensure any new/modified roles or capabilities from tasks are reflected in root
        plan_dict, sync_log = self._sync_root_collections_from_tasks(plan_dict)
        if sync_log:
            repairs_log.extend(sync_log)
            tiers_applied.add(2)

        # ---------------------------------------------------------
        # Validation & TIER 4: Surgical Feedback (if needed)
        # ---------------------------------------------------------
        is_valid, patches, corrupted_snippet = self._validate_constraints(plan_dict)
        if not is_valid:
            surgical_prompt = self._format_surgical_prompt(
                validation_error=validation_error,
                corrupted_snippet=corrupted_snippet,
                patches=patches,
            )
            return RepairResult(
                success=False,
                repaired_plan=None,
                tier_applied=4,
                repairs_log=repairs_log,
                surgical_prompt=surgical_prompt,
                original_error=validation_error,
            )

        # If no repairs were applied by Tiers 1-3, the error was not resolved
        if not tiers_applied or not repairs_log or plan_dict == raw_plan:
            surgical_prompt = self._format_surgical_prompt(
                validation_error=validation_error,
                corrupted_snippet={"raw_plan": raw_plan if isinstance(raw_plan, dict) else str(raw_plan)[:300]},
                patches=[{
                    "op": "replace",
                    "path": "/",
                    "value": "<valid WorkPlan>",
                    "reason": f"Plan cannot be automatically repaired; manual correction required: {validation_error}",
                }],
            )
            return RepairResult(
                success=False,
                repaired_plan=None,
                tier_applied=4,
                repairs_log=repairs_log,
                surgical_prompt=surgical_prompt,
                original_error=validation_error,
            )

        highest_tier = max(tiers_applied) if tiers_applied else 0
        return RepairResult(
            success=True,
            repaired_plan=plan_dict,
            tier_applied=highest_tier,
            repairs_log=repairs_log,
            surgical_prompt=None,
            original_error=validation_error,
        )

    # =============================================================
    # Tier 1 Implementation
    # =============================================================
    def _tier1_syntax_fix(self, text: str) -> tuple[dict | None, list[str], str | None]:
        repairs: list[str] = []
        raw = text.strip()

        # If already valid JSON, parse directly
        try:
            return json.loads(raw), repairs, None
        except json.JSONDecodeError:
            pass

        s = raw

        # Strip markdown code blocks
        if "```" in s:
            lines = s.splitlines()
            cleaned_lines = []
            in_code_block = False
            for line in lines:
                if line.strip().startswith("```"):
                    in_code_block = not in_code_block
                    continue
                if in_code_block:
                    cleaned_lines.append(line)
            if cleaned_lines:
                s = "\n".join(cleaned_lines).strip()
            else:
                s = re.sub(r"^```[a-zA-Z]*\n?", "", s, flags=re.MULTILINE)
                s = re.sub(r"```$", "", s, flags=re.MULTILINE).strip()
            repairs.append("Stripped markdown code block")

        # Extract JSON object substring if surrounded by extra text
        if not s.startswith("{") and "{" in s:
            start = s.find("{")
            end = s.rfind("}")
            if end > start:
                s = s[start : end + 1]
                repairs.append("Extracted JSON object from surrounding text")

        # Normalize Python literals outside strings (True -> true, False -> false, None -> null)
        s_lit = self._process_outside_quotes(
            s,
            lambda seg: re.sub(r"\bTrue\b", "true", re.sub(r"\bFalse\b", "false", re.sub(r"\bNone\b", "null", seg))),
        )
        if s_lit != s:
            s = s_lit
            repairs.append("Normalized Python literals (True/False/None to true/false/null)")

        # Normalize single quotes to double quotes
        s_quotes, quote_fixed = self._normalize_quotes(s)
        if quote_fixed:
            s = s_quotes
            repairs.append("Normalized single quotes to double quotes")

        # Fix unquoted keys outside strings
        def fix_unquoted(seg: str) -> str:
            return re.sub(r'(?<!["\w-])([a-zA-Z_][a-zA-Z0-9_-]*)\s*:', r'"\1":', seg)

        s_unquoted = self._process_outside_quotes(s, fix_unquoted)
        if s_unquoted != s:
            s = s_unquoted
            repairs.append("Quoted unquoted keys")

        # Remove trailing commas before } or ]
        def fix_trailing_commas(seg: str) -> str:
            return re.sub(r",\s*([\]\}])", r"\1", seg)

        s_trailing = self._process_outside_quotes(s, fix_trailing_commas)
        if s_trailing != s:
            s = s_trailing
            repairs.append("Removed trailing commas before ']' or '}'")

        # Fix missing commas between elements
        s_commas = self._insert_missing_commas(s)
        if s_commas != s:
            s = s_commas
            repairs.append("Inserted missing commas between elements")

        # Re-check trailing commas after missing comma insertion
        s_trailing2 = self._process_outside_quotes(s, fix_trailing_commas)
        if s_trailing2 != s:
            s = s_trailing2

        # Fix unclosed brackets/braces and unclosed strings (trailing)
        s_closed, brackets_fixed = self._balance_brackets(s)
        if brackets_fixed:
            s = s_closed
            repairs.append(brackets_fixed)

        # Attempt to parse
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed, repairs, None
            return None, repairs, f"Parsed JSON is not an object (got {type(parsed).__name__})"
        except json.JSONDecodeError as exc:
            return None, repairs, str(exc)

    def _process_outside_quotes(self, text: str, transform_func: Any) -> str:
        parts: list[str] = []
        i = 0
        n = len(text)
        outside_buf: list[str] = []
        while i < n:
            c = text[i]
            if c == '"':
                if outside_buf:
                    parts.append(transform_func("".join(outside_buf)))
                    outside_buf = []
                str_lit = [c]
                i += 1
                while i < n:
                    ch = text[i]
                    str_lit.append(ch)
                    if ch == "\\" and i + 1 < n:
                        i += 1
                        str_lit.append(text[i])
                    elif ch == '"':
                        break
                    i += 1
                parts.append("".join(str_lit))
            else:
                outside_buf.append(c)
            i += 1
        if outside_buf:
            parts.append(transform_func("".join(outside_buf)))
        return "".join(parts)

    def _normalize_quotes(self, s: str) -> tuple[str, bool]:
        out: list[str] = []
        i = 0
        n = len(s)
        fixed = False
        while i < n:
            c = s[i]
            if c == '"':
                out.append(c)
                i += 1
                while i < n:
                    ch = s[i]
                    out.append(ch)
                    if ch == "\\" and i + 1 < n:
                        i += 1
                        out.append(s[i])
                    elif ch == '"':
                        break
                    i += 1
            elif c == "'":
                fixed = True
                out.append('"')
                i += 1
                while i < n:
                    ch = s[i]
                    if ch == "\\" and i + 1 < n:
                        nxt = s[i + 1]
                        if nxt == "'":
                            out.append("'")
                            i += 2
                            continue
                        else:
                            out.append("\\")
                            out.append(nxt)
                            i += 2
                            continue
                    elif ch == "'":
                        out.append('"')
                        break
                    elif ch == '"':
                        out.append('\\"')
                    else:
                        out.append(ch)
                    i += 1
            else:
                out.append(c)
            i += 1
        return "".join(out), fixed

    def _insert_missing_commas(self, text_val: str) -> str:
        tokens: list[tuple[str, str]] = []
        i = 0
        n = len(text_val)
        while i < n:
            c = text_val[i]
            if c.isspace():
                start = i
                while i < n and text_val[i].isspace():
                    i += 1
                tokens.append(("WS", text_val[start:i]))
            elif c == '"':
                start = i
                i += 1
                while i < n:
                    ch = text_val[i]
                    if ch == "\\" and i + 1 < n:
                        i += 2
                        continue
                    elif ch == '"':
                        i += 1
                        break
                    i += 1
                tokens.append(("STR", text_val[start:i]))
            elif c in "{}[],:":
                tokens.append(("PUNCT", c))
                i += 1
            else:
                start = i
                while i < n and not text_val[i].isspace() and text_val[i] not in '{}[],:"':
                    i += 1
                tokens.append(("LIT", text_val[start:i]))

        non_ws = [(idx, t) for idx, t in enumerate(tokens) if t[0] != "WS"]
        insert_positions: list[int] = []
        context_stack: list[str] = []

        for k in range(len(non_ws) - 1):
            curr_pos, (curr_type, curr_val) = non_ws[k]
            next_pos, (next_type, next_val) = non_ws[k + 1]

            if curr_val in "{[":
                context_stack.append(curr_val)
            elif curr_val in "}]" and context_stack:
                context_stack.pop()

            is_curr_val = False
            if curr_type == "LIT" and curr_val not in "{}[],:":
                is_curr_val = True
            elif curr_type == "STR":
                if next_val != ":":
                    is_curr_val = True
            elif curr_val in "}]":
                is_curr_val = True

            is_next_entry = False
            if next_type == "STR":
                if k + 2 < len(non_ws) and non_ws[k + 2][1][1] == ":":
                    is_next_entry = True
                elif context_stack and context_stack[-1] == "[":
                    is_next_entry = True
            elif next_val in "{[":
                is_next_entry = True
            elif next_type == "LIT" and next_val not in "{}[],:":
                is_next_entry = True

            if is_curr_val and is_next_entry:
                insert_positions.append(curr_pos)

        if not insert_positions:
            return text_val

        out_toks: list[str] = []
        insert_set = set(insert_positions)
        for idx, tok in enumerate(tokens):
            out_toks.append(tok[1])
            if idx in insert_set:
                out_toks.append(",")
        return "".join(out_toks)

    def _balance_brackets(self, s: str) -> tuple[str, str | None]:
        i = 0
        n = len(s)
        stack: list[str] = []
        in_str = False
        repaired_actions: list[str] = []

        while i < n:
            c = s[i]
            if c == '"':
                escaped = False
                j = i - 1
                while j >= 0 and s[j] == "\\":
                    escaped = not escaped
                    j -= 1
                if not escaped:
                    in_str = not in_str
            elif not in_str:
                if c in "{[":
                    stack.append(c)
                elif c in "}]":
                    if stack:
                        if (c == "}" and stack[-1] == "{") or (c == "]" and stack[-1] == "["):
                            stack.pop()
            i += 1

        if in_str:
            s += '"'
            repaired_actions.append("closed trailing string")

        trimmed = s.rstrip()
        if trimmed.endswith(":"):
            s = trimmed + ' ""'
            repaired_actions.append("completed hanging colon")
        elif trimmed.endswith(","):
            s = trimmed[:-1]
            repaired_actions.append("removed trailing comma at end")

        if stack:
            closing = ["}" if b == "{" else "]" for b in reversed(stack)]
            s += "".join(closing)
            repaired_actions.append(f"closed missing brackets '{''.join(closing)}'")

        msg = f"Fixed bracket balance: {', '.join(repaired_actions)}" if repaired_actions else None
        return s, msg

    # =============================================================
    # Tier 2 Implementation
    # =============================================================
    def _tier2_schema_normalization(self, plan: dict) -> tuple[dict, list[str]]:
        repairs: list[str] = []

        # 1. Root defaults & type coercions
        raw_depth = plan.get("depth")
        if raw_depth is None:
            plan["depth"] = 1
            repairs.append("Set default depth=1")
        elif isinstance(raw_depth, str):
            try:
                plan["depth"] = int(raw_depth.strip())
                repairs.append(f"Coerced depth string '{raw_depth}' to integer {plan['depth']}")
            except ValueError:
                plan["depth"] = 1
                repairs.append("Reset invalid depth to 1")
        elif not isinstance(raw_depth, int):
            plan["depth"] = 1
            repairs.append("Reset non-integer depth to 1")

        raw_max_attempts = plan.get("max_attempts")
        if raw_max_attempts is None:
            plan["max_attempts"] = 3
            repairs.append("Set default max_attempts=3")
        elif isinstance(raw_max_attempts, str):
            try:
                plan["max_attempts"] = int(raw_max_attempts.strip())
                repairs.append(f"Coerced max_attempts string '{raw_max_attempts}' to integer {plan['max_attempts']}")
            except ValueError:
                plan["max_attempts"] = 3
                repairs.append("Reset invalid max_attempts to 3")
        elif not isinstance(raw_max_attempts, int):
            plan["max_attempts"] = 3
            repairs.append("Reset non-integer max_attempts to 3")

        if plan.get("assumptions") is None or not isinstance(plan.get("assumptions"), list):
            plan["assumptions"] = []
            repairs.append("Set default assumptions=[]")

        if plan.get("dependencies") is None or not isinstance(plan.get("dependencies"), list):
            plan["dependencies"] = []
            repairs.append("Set default dependencies=[]")

        if plan.get("skills") is None or not isinstance(plan.get("skills"), list):
            plan["skills"] = []
            repairs.append("Set default root skills=[]")

        if plan.get("side_effects") is None or not isinstance(plan.get("side_effects"), list):
            plan["side_effects"] = []
            repairs.append("Set default root side_effects=[]")

        if plan.get("roles") is None or not isinstance(plan.get("roles"), list):
            plan["roles"] = []
            repairs.append("Set default root roles=[]")

        if plan.get("capabilities") is None or not isinstance(plan.get("capabilities"), list):
            plan["capabilities"] = []
            repairs.append("Set default root capabilities=[]")

        if plan.get("expected_evidence") is None or not isinstance(plan.get("expected_evidence"), list):
            plan["expected_evidence"] = []

        # 2. WorkItem (tasks) normalization
        tasks = plan.get("tasks")
        if isinstance(tasks, list):
            for i, task in enumerate(tasks):
                if not isinstance(task, dict):
                    continue

                raw_timeout = task.get("timeout_seconds")
                if raw_timeout is None:
                    task["timeout_seconds"] = 3600
                    repairs.append(f"Set default timeout_seconds=3600 for task {i}")
                elif isinstance(raw_timeout, str):
                    try:
                        task["timeout_seconds"] = int(raw_timeout.strip())
                        repairs.append(f"Coerced timeout_seconds string to int for task {i}")
                    except ValueError:
                        task["timeout_seconds"] = 3600
                        repairs.append(f"Reset invalid timeout_seconds to 3600 for task {i}")
                elif not isinstance(raw_timeout, int):
                    task["timeout_seconds"] = 3600
                    repairs.append(f"Reset non-integer timeout_seconds to 3600 for task {i}")

                raw_side_effect = task.get("side_effect")
                if raw_side_effect is None:
                    task["side_effect"] = "read"
                    repairs.append(f"Set default side_effect='read' for task {i}")
                else:
                    if isinstance(raw_side_effect, (list, tuple)) and raw_side_effect:
                        raw_side_effect = raw_side_effect[0]
                    se_str = str(raw_side_effect).strip().lower()
                    if se_str == "none" or se_str not in (SIDE_EFFECTS - {"none"}):
                        task["side_effect"] = "read"
                        repairs.append(f"Normalized task {i} invalid/none side_effect to 'read'")
                    else:
                        task["side_effect"] = se_str

                if task.get("skills") is None or not isinstance(task.get("skills"), list):
                    task["skills"] = []
                    repairs.append(f"Set default skills=[] for task {i}")

                raw_caps = task.get("capabilities", [])
                if not isinstance(raw_caps, list):
                    raw_caps = [raw_caps] if raw_caps else []
                norm_caps = []
                for c in raw_caps:
                    c_clean = str(c).strip().lower()
                    c_norm = CAPABILITY_ALIASES.get(c_clean, c_clean)
                    if c_norm in CAPABILITIES:
                        if c_norm not in norm_caps:
                            norm_caps.append(c_norm)
                    else:
                        repairs.append(f"Discarded invalid capability '{c}' from task {i}")
                task["capabilities"] = norm_caps

                raw_role = task.get("role")
                if raw_role:
                    role_str = str(raw_role).strip().lower()
                    if role_str in _ROLE_ALIASES:
                        task["role"] = _ROLE_ALIASES[role_str]
                        repairs.append(f"Normalized role '{role_str}' to '{task['role']}' for task {i}")
                    else:
                        task["role"] = role_str

                if task.get("role") in {"researcher", "reviewer"}:
                    if task.get("side_effect") in {"write", "external"}:
                        task["side_effect"] = "read"
                        repairs.append(f"Enforced read-only side_effect='read' for {task['role']} task {i}")
                    if "write" in task.get("capabilities", []):
                        task["capabilities"] = [c for c in task["capabilities"] if c != "write"]
                        repairs.append(f"Removed 'write' capability from {task['role']} task {i}")

        return plan, repairs

    def _sync_root_collections_from_tasks(self, plan: dict) -> tuple[dict, list[str]]:
        repairs: list[str] = []
        tasks = plan.get("tasks", [])
        if not isinstance(tasks, list):
            return plan, repairs

        root_roles = []
        for r in plan.get("roles", []):
            r_str = str(r).strip().lower()
            r_norm = _ROLE_ALIASES.get(r_str, r_str)
            if r_norm not in root_roles:
                root_roles.append(r_norm)

        for task in tasks:
            if isinstance(task, dict) and task.get("role"):
                task_role = task["role"]
                if task_role not in root_roles:
                    root_roles.append(task_role)
                    repairs.append(f"Added missing task role '{task_role}' to root roles")
        plan["roles"] = root_roles

        root_side_effects = list(dict.fromkeys(plan.get("side_effects", [])))
        for task in tasks:
            if isinstance(task, dict) and task.get("side_effect"):
                se = task["side_effect"]
                if se not in root_side_effects:
                    root_side_effects.append(se)
                    repairs.append(f"Added missing task side_effect '{se}' to root side_effects")
        plan["side_effects"] = root_side_effects

        root_caps = []
        for c in plan.get("capabilities", []):
            c_clean = str(c).strip().lower()
            c_norm = CAPABILITY_ALIASES.get(c_clean, c_clean)
            if c_norm in CAPABILITIES:
                if c_norm not in root_caps:
                    root_caps.append(c_norm)
            else:
                repairs.append(f"Discarded invalid root capability '{c}'")

        for task in tasks:
            if isinstance(task, dict):
                for tc in task.get("capabilities", []):
                    if tc in CAPABILITIES and tc not in root_caps:
                        root_caps.append(tc)
                        repairs.append(f"Added missing task capability '{tc}' to root capabilities")
        plan["capabilities"] = root_caps

        if not plan.get("expected_evidence"):
            ev_list = []
            for task in tasks:
                if isinstance(task, dict):
                    for ev in task.get("expected_evidence", []):
                        if ev and ev not in ev_list:
                            ev_list.append(ev)
            if ev_list:
                plan["expected_evidence"] = ev_list
                repairs.append("Aggregated root expected_evidence from tasks")

        return plan, repairs

    # =============================================================
    # Tier 3 Implementation (DAG Heal)
    # =============================================================
    def _tier3_dag_heal(self, plan: dict) -> tuple[dict, list[str]]:
        repairs: list[str] = []
        tasks = plan.get("tasks")
        if not isinstance(tasks, list):
            return plan, repairs

        existing_ids = set()
        for t in tasks:
            if isinstance(t, dict) and t.get("item_id"):
                existing_ids.add(str(t["item_id"]).strip())

        id_counter = 1
        for i, t in enumerate(tasks):
            if isinstance(t, dict):
                cur_id = str(t.get("item_id") or "").strip()
                if not cur_id:
                    while f"w-{id_counter}" in existing_ids:
                        id_counter += 1
                    new_id = f"w-{id_counter}"
                    existing_ids.add(new_id)
                    t["item_id"] = new_id
                    id_counter += 1
                    repairs.append(f"Generated missing item_id '{new_id}' for task index {i}")

        valid_node_ids = {str(t["item_id"]).strip() for t in tasks if isinstance(t, dict) and t.get("item_id")}

        raw_deps = plan.get("dependencies", [])
        if not isinstance(raw_deps, list):
            raw_deps = []

        edge_records = []
        unparsed_deps = []
        for dep in raw_deps:
            parsed_edges = self._parse_dependency_string(str(dep))
            if not parsed_edges:
                if str(dep).strip() in valid_node_ids:
                    unparsed_deps.append(str(dep).strip())
                else:
                    repairs.append(f"Removed unparseable/dangling dependency: '{dep}'")
            else:
                for u, v, sep in parsed_edges:
                    edge_records.append({"u": u, "v": v, "sep": sep, "orig": str(dep)})

        clean_edges = []
        for e in edge_records:
            u, v = e["u"], e["v"]
            if u not in valid_node_ids or v not in valid_node_ids:
                repairs.append(f"Removed dangling dependency edge '{u}' -> '{v}' (item_id not found in tasks)")
            else:
                clean_edges.append(e)

        kept_edges, removed_edges = self._break_cycles_max_edges(valid_node_ids, clean_edges)
        for rem in removed_edges:
            repairs.append(f"Removed cyclic dependency edge '{rem['u']}' -> '{rem['v']}' to heal DAG")

        reconstructed: list[str] = []
        for ud in unparsed_deps:
            if ud not in reconstructed:
                reconstructed.append(ud)

        for edge in kept_edges:
            dep_str = f"{edge['u']}{edge['sep']}{edge['v']}"
            if dep_str not in reconstructed:
                reconstructed.append(dep_str)

        plan["dependencies"] = reconstructed
        return plan, repairs

    def _parse_dependency_string(self, dep: str) -> list[tuple[str, str, str]]:
        dep = dep.strip()
        if not dep:
            return []

        for sep in ("→", "->", "=>"):
            if sep in dep:
                parts = [p.strip() for p in dep.split(sep) if p.strip()]
                if len(parts) >= 2:
                    return [(parts[i], parts[i + 1], f" {sep} ") for i in range(len(parts) - 1)]

        m = re.split(r"\bdepends\s+on\b", dep, flags=re.IGNORECASE)
        if len(m) == 2 and m[0].strip() and m[1].strip():
            return [(m[0].strip(), m[1].strip(), " depends on ")]

        m = re.split(r"\bdepends\b", dep, flags=re.IGNORECASE)
        if len(m) == 2 and m[0].strip() and m[1].strip():
            return [(m[0].strip(), m[1].strip(), " depends ")]

        if ":" in dep:
            parts = [p.strip() for p in dep.split(":") if p.strip()]
            if len(parts) >= 2:
                return [(parts[i], parts[i + 1], ": ") for i in range(len(parts) - 1)]

        return []

    def _is_dag(self, nodes: set[str], edges: list[tuple[str, str]]) -> bool:
        in_degree = {u: 0 for u in nodes}
        adj = defaultdict(list)
        for u, v in edges:
            in_degree[v] = in_degree.get(v, 0) + 1
            adj[u].append(v)

        queue = deque([u for u in nodes if in_degree[u] == 0])
        visited_count = 0
        while queue:
            u = queue.popleft()
            visited_count += 1
            for v in adj[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    queue.append(v)

        return visited_count == len(nodes)

    def _break_cycles_max_edges(self, nodes: set[str], edge_records: list[dict]) -> tuple[list[dict], list[dict]]:
        n_edges = len(edge_records)
        if n_edges == 0:
            return [], []

        kept = []
        removed = []
        for e in edge_records:
            if e["u"] == e["v"]:
                removed.append(e)
            else:
                kept.append(e)

        current_edges = [(e["u"], e["v"]) for e in kept]
        if self._is_dag(nodes, current_edges):
            return kept, removed

        n_kept = len(kept)
        for k in range(1, n_kept + 1):
            for to_remove_indices in itertools.combinations(range(n_kept), k):
                remove_set = set(to_remove_indices)
                remaining = [kept[i] for i in range(n_kept) if i not in remove_set]
                rem_edges = [(e["u"], e["v"]) for e in remaining]
                if self._is_dag(nodes, rem_edges):
                    for idx in to_remove_indices:
                        removed.append(kept[idx])
                    return remaining, removed

        return [], edge_records

    # =============================================================
    # Tier 4 Validation & Feedback Implementation
    # =============================================================
    def _validate_constraints(self, plan: dict) -> tuple[bool, list[dict], dict]:
        patches: list[dict] = []
        corrupted: dict = {}

        # 1. Root checks
        plan_id = plan.get("plan_id")
        if not plan_id or not str(plan_id).strip():
            patches.append({
                "op": "replace",
                "path": "/plan_id",
                "value": "<non-empty string, max 120 chars>",
                "reason": "plan_id must be non-empty",
            })
            corrupted["plan_id"] = plan_id

        intent = plan.get("intent")
        if not intent or not str(intent).strip():
            patches.append({
                "op": "replace",
                "path": "/intent",
                "value": "<non-empty string, max 1200 chars describing intent>",
                "reason": "intent must be non-empty",
            })
            corrupted["intent"] = intent

        cc = plan.get("completion_condition")
        if not cc or not str(cc).strip():
            patches.append({
                "op": "replace",
                "path": "/completion_condition",
                "value": "<non-empty string, max 700 chars defining completion condition>",
                "reason": "completion_condition must be non-empty",
            })
            corrupted["completion_condition"] = cc

        tasks = plan.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            patches.append({
                "op": "replace",
                "path": "/tasks",
                "value": [
                    {
                        "item_id": "w-1",
                        "objective": "<goal>",
                        "role": "coder",
                        "capabilities": ["local"],
                        "expected_evidence": ["receipt"],
                        "readback": "<readback>",
                        "timeout_seconds": 3600,
                        "side_effect": "read",
                    }
                ],
                "reason": "tasks must be a non-empty list of WorkItem dicts (1 to 12 items)",
            })
            corrupted["tasks"] = tasks
            return False, patches, corrupted

        if len(tasks) > 12:
            patches.append({
                "op": "replace",
                "path": "/tasks",
                "value": "<list with at most 12 items>",
                "reason": f"tasks has {len(tasks)} items; maximum allowed is 12",
            })
            corrupted["task_count"] = len(tasks)

        # 2. Task-level checks
        corrupted_tasks: list[dict] = []
        allowed_child_roles = (ROLE_CONTRACTS - {"main"}) if "ROLE_CONTRACTS" in globals() else {
            "worker", "coder", "debugger", "researcher", "verifier", "reviewer", "coordinator", "cron"
        }

        for i, t in enumerate(tasks):
            if not isinstance(t, dict):
                patches.append({
                    "op": "replace",
                    "path": f"/tasks/{i}",
                    "value": "<WorkItem dict>",
                    "reason": "WorkItem must be an object",
                })
                corrupted_tasks.append({"index": i, "value": t})
                continue

            t_corrupted: dict = {}

            item_id = t.get("item_id")
            if not item_id or not str(item_id).strip():
                patches.append({
                    "op": "replace",
                    "path": f"/tasks/{i}/item_id",
                    "value": f"w-{i+1}",
                    "reason": "item_id must be non-empty",
                })
                t_corrupted["item_id"] = item_id

            obj = t.get("objective")
            if not obj or not str(obj).strip():
                patches.append({
                    "op": "replace",
                    "path": f"/tasks/{i}/objective",
                    "value": "<non-empty string, max 1200 chars describing task objective>",
                    "reason": "objective must be non-empty",
                })
                t_corrupted["objective"] = obj

            rb = t.get("readback")
            if not rb or not str(rb).strip():
                patches.append({
                    "op": "replace",
                    "path": f"/tasks/{i}/readback",
                    "value": "<non-empty string, max 700 chars describing expected readback>",
                    "reason": "readback must be non-empty",
                })
                t_corrupted["readback"] = rb

            ev = t.get("expected_evidence")
            if not isinstance(ev, list) or not ev or not any(str(x).strip() for x in ev):
                patches.append({
                    "op": "replace",
                    "path": f"/tasks/{i}/expected_evidence",
                    "value": ["receipt", "readback"],
                    "reason": "expected_evidence must be a non-empty list of strings",
                })
                t_corrupted["expected_evidence"] = ev

            role = t.get("role")
            if role == "main":
                patches.append({
                    "op": "replace",
                    "path": f"/tasks/{i}/role",
                    "value": "coder",
                    "reason": "Role 'main' cannot be used in a WorkItem",
                })
                t_corrupted["role"] = role
            elif role not in allowed_child_roles:
                patches.append({
                    "op": "replace",
                    "path": f"/tasks/{i}/role",
                    "value": "<valid child role: coder|debugger|researcher|verifier|reviewer|worker>",
                    "reason": f"Unsupported WorkItem role '{role}'",
                })
                t_corrupted["role"] = role

            se = t.get("side_effect")
            if se == "none" or se not in (SIDE_EFFECTS - {"none"}):
                patches.append({
                    "op": "replace",
                    "path": f"/tasks/{i}/side_effect",
                    "value": "read",
                    "reason": "WorkItem side_effect cannot be 'none'",
                })
                t_corrupted["side_effect"] = se

            if t_corrupted:
                t_corrupted["item_id"] = t.get("item_id", f"index-{i}")
                corrupted_tasks.append(t_corrupted)

        if corrupted_tasks:
            corrupted["tasks"] = corrupted_tasks

        # 3. Root expected_evidence check
        root_ev = plan.get("expected_evidence")
        if not isinstance(root_ev, list) or not root_ev or not any(str(x).strip() for x in root_ev):
            patches.append({
                "op": "replace",
                "path": "/expected_evidence",
                "value": ["receipt"],
                "reason": "expected_evidence must be a non-empty list of strings",
            })
            corrupted["expected_evidence"] = root_ev

        return (len(patches) == 0, patches, corrupted)

    def _format_surgical_prompt(self, validation_error: str, corrupted_snippet: dict, patches: list[dict]) -> str:
        prompt_lines = [
            "### PLAN REPAIR FEEDBACK (Tier 4 Surgical Prompt)",
            f"Original validation error: {validation_error}",
            "",
            "Corrupted fragment:",
            json.dumps(corrupted_snippet, ensure_ascii=False, indent=2),
            "",
            "Required fixes (RFC 6902 JSON Patch format):",
            json.dumps(patches, ensure_ascii=False, indent=2),
            "",
            "Instructions: Apply the specified JSON Patch operations to repair the WorkPlan without modifying unchanged components.",
        ]
        return "\n".join(prompt_lines)
