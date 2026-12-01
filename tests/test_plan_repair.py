"""Unit tests for plan_repair.py (4-tier WorkPlan repair pipeline)."""

import json
import os
import sys
from pathlib import Path
import pytest

PLUGIN_DIR = str(Path(__file__).resolve().parent.parent)
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)


from plan_repair import PlanRepairPipeline, RepairResult
from turn_frame import WorkPlan


@pytest.fixture
def pipeline():
    return PlanRepairPipeline()


def _valid_base_plan_dict() -> dict:
    return {
        "plan_id": "p-100",
        "intent": "Wykonaj zadanie wzorcowe.",
        "assumptions": ["Wszystkie zasoby dostepne"],
        "depth": 1,
        "max_attempts": 3,
        "dependencies": [],
        "roles": ["coder"],
        "side_effects": ["read"],
        "capabilities": ["local"],
        "skills": [],
        "completion_condition": "Zadanie zrealizowane z dowodem.",
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Odczytaj stan i wykonaj obliczenie.",
                "context": "Kontekst zadania",
                "role": "coder",
                "capabilities": ["local"],
                "skills": [],
                "expected_evidence": ["receipt"],
                "readback": "Wynik obliczenia",
                "timeout_seconds": 3600,
                "side_effect": "read",
            }
        ],
    }


# ============================================================================
# TIER 1: Syntax Fix Tests
# ============================================================================

def test_tier1_single_quotes_repair(pipeline):
    """Test fixing single quotes in JSON string."""
    plan_dict = _valid_base_plan_dict()
    # Serialize to Python repr with single quotes
    bad_syntax = str(plan_dict)
    res = pipeline.repair(bad_syntax, "SyntaxError: Unexpected token ' in JSON")

    assert res.success is True
    assert res.tier_applied == 1
    assert any("single quotes" in log.lower() for log in res.repairs_log)
    assert res.repaired_plan["plan_id"] == "p-100"
    # Ensure it produces a valid WorkPlan
    wp = WorkPlan.from_mapping(res.repaired_plan)
    assert wp.plan_id == "p-100"


def test_tier1_unquoted_keys_repair(pipeline):
    """Test fixing unquoted keys in JSON string."""
    bad_syntax = """{
        plan_id: "p-unquoted",
        intent: "Cel planu bez cudzysłowów w kluczach",
        depth: 1,
        max_attempts: 3,
        assumptions: [],
        dependencies: [],
        roles: ["coder"],
        side_effects: ["read"],
        capabilities: ["local"],
        skills: [],
        completion_condition: "Warunek ukonczenia",
        expected_evidence: ["receipt"],
        tasks: [{
            item_id: "w-1",
            objective: "Cel zadania",
            role: "coder",
            capabilities: ["local"],
            skills: [],
            expected_evidence: ["receipt"],
            readback: "Wynik odczytu",
            timeout_seconds: 3600,
            side_effect: "read"
        }]
    }"""
    res = pipeline.repair(bad_syntax, "JSONDecodeError: Expecting property name")
    assert res.success is True
    assert res.tier_applied == 1
    assert any("unquoted keys" in log.lower() for log in res.repairs_log)
    assert res.repaired_plan["plan_id"] == "p-unquoted"


def test_tier1_trailing_commas_repair(pipeline):
    """Test removing trailing commas before } or ]."""
    bad_syntax = """{
        "plan_id": "p-trailing",
        "intent": "Cel z trailing comma",
        "depth": 1,
        "max_attempts": 3,
        "assumptions": [],
        "dependencies": [],
        "roles": ["coder",],
        "side_effects": ["read"],
        "capabilities": ["local"],
        "skills": [],
        "completion_condition": "Warunek ukonczenia",
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Cel zadania",
                "role": "coder",
                "capabilities": ["local"],
                "skills": [],
                "expected_evidence": ["receipt"],
                "readback": "Odczyt",
                "timeout_seconds": 3600,
                "side_effect": "read",
            },
        ],
    }"""
    res = pipeline.repair(bad_syntax, "JSONDecodeError: Trailing comma")
    assert res.success is True
    assert res.tier_applied == 1
    assert any("trailing comma" in log.lower() for log in res.repairs_log)
    assert res.repaired_plan["plan_id"] == "p-trailing"


def test_tier1_missing_commas_between_elements(pipeline):
    """Test inserting missing commas between items in lists or dicts."""
    bad_syntax = """{
        "plan_id": "p-missing-commas"
        "intent": "Cel z brakujacymi przecinkami"
        "depth": 1
        "max_attempts": 3
        "assumptions": []
        "dependencies": []
        "roles": ["coder", "verifier"]
        "side_effects": ["read"]
        "capabilities": ["local"]
        "skills": []
        "completion_condition": "Warunek ukonczenia"
        "expected_evidence": ["receipt"]
        "tasks": [
            {
                "item_id": "w-1"
                "objective": "Cel 1"
                "role": "coder"
                "capabilities": ["local"]
                "skills": []
                "expected_evidence": ["receipt"]
                "readback": "Odczyt 1"
                "timeout_seconds": 3600
                "side_effect": "read"
            }
            {
                "item_id": "w-2"
                "objective": "Cel 2"
                "role": "verifier"
                "capabilities": ["local"]
                "skills": []
                "expected_evidence": ["receipt"]
                "readback": "Odczyt 2"
                "timeout_seconds": 3600
                "side_effect": "read"
            }
        ]
    }"""
    res = pipeline.repair(bad_syntax, "JSONDecodeError: Expecting ',' delimiter")
    assert res.success is True
    assert res.tier_applied == 1
    assert any("missing commas" in log.lower() for log in res.repairs_log)
    assert len(res.repaired_plan["tasks"]) == 2


def test_tier1_missing_closing_brackets(pipeline):
    """Test balancing truncated JSON with unclosed brackets."""
    bad_syntax = """{
        "plan_id": "p-unclosed",
        "intent": "Truncated JSON",
        "depth": 1,
        "max_attempts": 3,
        "assumptions": [],
        "dependencies": [],
        "roles": ["coder"],
        "side_effects": ["read"],
        "capabilities": ["local"],
        "skills": [],
        "completion_condition": "Done",
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Zadanie",
                "role": "coder",
                "capabilities": ["local"],
                "skills": [],
                "expected_evidence": ["receipt"],
                "readback": "Done",
                "timeout_seconds": 3600,
                "side_effect": "read"
    """
    res = pipeline.repair(bad_syntax, "JSONDecodeError: Unexpected end of data")
    assert res.success is True
    assert res.tier_applied == 1
    assert any("bracket balance" in log.lower() or "closed missing brackets" in log.lower() for log in res.repairs_log)
    assert res.repaired_plan["plan_id"] == "p-unclosed"


def test_tier1_markdown_code_block_stripping(pipeline):
    """Test extracting JSON from markdown fences and surroundings."""
    plan_dict = _valid_base_plan_dict()
    bad_syntax = f"Oto wygenerowany plan:\n```json\n{json.dumps(plan_dict, indent=2)}\n```\nMam nadzieje, ze poprawny."
    res = pipeline.repair(bad_syntax, "JSONDecodeError")
    assert res.success is True
    assert res.tier_applied == 1
    assert any("markdown" in log.lower() or "extracted" in log.lower() for log in res.repairs_log)
    assert res.repaired_plan["plan_id"] == plan_dict["plan_id"]


# ============================================================================
# TIER 2: Schema Normalization Tests
# ============================================================================

def test_tier2_fills_missing_defaults(pipeline):
    """Test populating missing fields with default values."""
    plan_input = {
        "plan_id": "p-defaults",
        "intent": "Test domyslnych wartosci",
        "completion_condition": "Ukonczono",
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Zrob cos",
                "role": "coder",
                "expected_evidence": ["receipt"],
                "readback": "Odczyt",
                # missing timeout_seconds, side_effect, skills
            }
        ],
        # missing depth, max_attempts, assumptions, dependencies, skills, roles, capabilities, side_effects
    }
    res = pipeline.repair(plan_input, "Missing required schema fields")
    assert res.success is True
    assert res.tier_applied == 2
    repaired = res.repaired_plan
    assert repaired["depth"] == 1
    assert repaired["max_attempts"] == 3
    assert repaired["assumptions"] == []
    assert repaired["dependencies"] == []
    assert repaired["skills"] == []
    assert repaired["tasks"][0]["timeout_seconds"] == 3600
    assert repaired["tasks"][0]["side_effect"] == "read"
    assert repaired["tasks"][0]["skills"] == []


def test_tier2_type_coercion(pipeline):
    """Test coercing string numbers to int for depth, max_attempts, timeout_seconds."""
    plan_input = {
        "plan_id": "p-coerce",
        "intent": "Koercja typow",
        "completion_condition": "Zrobione",
        "depth": "2",
        "max_attempts": "3",
        "assumptions": [],
        "dependencies": [],
        "roles": ["coder"],
        "side_effects": ["read"],
        "capabilities": ["local"],
        "skills": [],
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Cel",
                "role": "coder",
                "capabilities": ["local"],
                "skills": [],
                "expected_evidence": ["receipt"],
                "readback": "Gotowe",
                "timeout_seconds": "1800",
                "side_effect": "read",
            }
        ],
    }
    res = pipeline.repair(plan_input, "Type error: depth must be int")
    assert res.success is True
    assert res.tier_applied == 2
    assert res.repaired_plan["depth"] == 2
    assert res.repaired_plan["max_attempts"] == 3
    assert res.repaired_plan["tasks"][0]["timeout_seconds"] == 1800
    assert isinstance(res.repaired_plan["depth"], int)
    assert isinstance(res.repaired_plan["max_attempts"], int)
    assert isinstance(res.repaired_plan["tasks"][0]["timeout_seconds"], int)


def test_tier2_role_aliases_normalization(pipeline):
    """Test normalizing role aliases like 'research' -> 'researcher', 'code' -> 'coder'."""
    plan_input = {
        "plan_id": "p-roles",
        "intent": "Testowanie aliasow rol",
        "completion_condition": "Koniec",
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Badaj",
                "role": "research",  # alias -> researcher
                "expected_evidence": ["receipt"],
                "readback": "Wynik",
            },
            {
                "item_id": "w-2",
                "objective": "Programuj",
                "role": "code",  # alias -> coder
                "expected_evidence": ["receipt"],
                "readback": "Wynik",
            },
            {
                "item_id": "w-3",
                "objective": "Sprawdz",
                "role": "verify",  # alias -> verifier
                "expected_evidence": ["receipt"],
                "readback": "Wynik",
            },
        ],
    }
    res = pipeline.repair(plan_input, "unsupported WorkItem role: research")
    assert res.success is True
    assert res.tier_applied == 2
    roles = [t["role"] for t in res.repaired_plan["tasks"]]
    assert roles == ["researcher", "coder", "verifier"]
    assert set(roles).issuperset({"researcher", "coder", "verifier"})
    assert set(res.repaired_plan["roles"]).issuperset({"researcher", "coder", "verifier"})


def test_tier2_syncs_root_collections_from_tasks(pipeline):
    """Test adding missing task roles, side_effects, and capabilities to root plan."""
    plan_input = {
        "plan_id": "p-sync",
        "intent": "Synchronizacja kolekcji",
        "completion_condition": "Zrobione",
        "roles": [],  # empty
        "side_effects": [],  # empty
        "capabilities": [],  # empty
        "expected_evidence": [],  # empty
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Pisz kod",
                "role": "coder",
                "capabilities": ["local", "terminal"],
                "expected_evidence": ["receipt", "test_report"],
                "readback": "Koniec",
                "side_effect": "write",
            }
        ],
    }
    res = pipeline.repair(plan_input, "roles must include every WorkItem role")
    assert res.success is True
    assert res.tier_applied == 2
    repaired = res.repaired_plan
    assert "coder" in repaired["roles"]
    assert "write" in repaired["side_effects"]
    assert "local" in repaired["capabilities"]
    assert "terminal" in repaired["capabilities"]
    assert "receipt" in repaired["expected_evidence"]


def test_tier2_capability_aliases_and_filters_unsupported(pipeline):
    """Test capability alias normalization and filtering of invalid capabilities."""
    plan_input = {
        "plan_id": "p-caps",
        "intent": "Testowanie capabilities",
        "completion_condition": "Done",
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Cel",
                "role": "coder",
                "capabilities": ["read", "file", "invalid_capability_xyz"],
                "expected_evidence": ["receipt"],
                "readback": "Done",
            }
        ],
    }
    res = pipeline.repair(plan_input, "unsupported capabilities")
    assert res.success is True
    assert res.tier_applied == 2
    task_caps = res.repaired_plan["tasks"][0]["capabilities"]
    assert "local" in task_caps
    assert "invalid_capability_xyz" not in task_caps
    assert "read" not in task_caps  # mapped to local


def test_tier2_enforces_read_only_for_researcher_and_reviewer(pipeline):
    """Test enforcing read-only constraints for researcher and reviewer tasks."""
    plan_input = {
        "plan_id": "p-readonly",
        "intent": "Ograniczenia odczytu dla badacza",
        "completion_condition": "Done",
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Badaj dokumenty",
                "role": "researcher",
                "side_effect": "write",  # Invalid for researcher
                "capabilities": ["local", "write"],  # "write" invalid for researcher
                "expected_evidence": ["receipt"],
                "readback": "Done",
            }
        ],
    }
    res = pipeline.repair(plan_input, "researcher WorkItem must be read-only")
    assert res.success is True
    assert res.tier_applied == 2
    task = res.repaired_plan["tasks"][0]
    assert task["side_effect"] == "read"
    assert "write" not in task["capabilities"]


# ============================================================================
# TIER 3: DAG Heal Tests
# ============================================================================

def test_tier3_generates_missing_item_ids(pipeline):
    """Test automatic generation of missing item_id in format w-{numer}."""
    plan_input = {
        "plan_id": "p-gen-ids",
        "intent": "Generowanie item_id",
        "completion_condition": "Done",
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "objective": "Task 1",
                "role": "coder",
                "expected_evidence": ["receipt"],
                "readback": "Done",
            },
            {
                "item_id": "custom-id",
                "objective": "Task 2",
                "role": "verifier",
                "expected_evidence": ["receipt"],
                "readback": "Done",
            },
            {
                "item_id": "",
                "objective": "Task 3",
                "role": "researcher",
                "expected_evidence": ["receipt"],
                "readback": "Done",
            },
        ],
    }
    res = pipeline.repair(plan_input, "item_id must be non-empty")
    assert res.success is True
    assert res.tier_applied == 3
    tasks = res.repaired_plan["tasks"]
    assert tasks[0]["item_id"] == "w-1"
    assert tasks[1]["item_id"] == "custom-id"
    assert tasks[2]["item_id"] == "w-2"


def test_tier3_removes_dangling_dependencies(pipeline):
    """Test removing dependencies that point to non-existent item_ids."""
    plan_input = {
        "plan_id": "p-dangling",
        "intent": "Wiszace zaleznosci",
        "completion_condition": "Done",
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Task 1",
                "role": "coder",
                "expected_evidence": ["receipt"],
                "readback": "Done",
            },
            {
                "item_id": "w-2",
                "objective": "Task 2",
                "role": "verifier",
                "expected_evidence": ["receipt"],
                "readback": "Done",
            },
        ],
        "dependencies": ["w-1 -> w-2", "w-1 -> ghost_task_404", "unknown_task -> w-2"],
    }
    res = pipeline.repair(plan_input, "Dangling dependency")
    assert res.success is True
    assert res.tier_applied == 3
    deps = res.repaired_plan["dependencies"]
    assert len(deps) == 1
    assert "ghost_task_404" not in str(deps)
    assert "unknown_task" not in str(deps)


def test_tier3_cycle_detection_and_removal_preserves_max_edges(pipeline):
    """Test detecting cycle in 'w-1→w-2→w-1' and removing minimal edge to keep max edges."""
    plan_input = {
        "plan_id": "p-cycle",
        "intent": "Usuwanie cykli z zachowaniem max krawedzi",
        "completion_condition": "Done",
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Task 1",
                "role": "coder",
                "expected_evidence": ["receipt"],
                "readback": "Done",
            },
            {
                "item_id": "w-2",
                "objective": "Task 2",
                "role": "verifier",
                "expected_evidence": ["receipt"],
                "readback": "Done",
            },
        ],
        "dependencies": ["w-1→w-2→w-1"],
    }
    res = pipeline.repair(plan_input, "Cyclic dependency detected")
    assert res.success is True
    assert res.tier_applied == 3
    deps = res.repaired_plan["dependencies"]
    assert len(deps) == 1
    # Exactly one edge preserved, cycle broken
    assert any("w-1" in d and "w-2" in d for d in deps)


def test_tier3_multi_hop_cycle_removal(pipeline):
    """Test breaking 3-node cycle w-1 -> w-2 -> w-3 -> w-1, keeping 2 of 3 edges."""
    plan_input = {
        "plan_id": "p-cycle-3",
        "intent": "3-skokowy cykl",
        "completion_condition": "Done",
        "expected_evidence": ["receipt"],
        "tasks": [
            {"item_id": "w-1", "objective": "T1", "role": "coder", "expected_evidence": ["receipt"], "readback": "D"},
            {"item_id": "w-2", "objective": "T2", "role": "coder", "expected_evidence": ["receipt"], "readback": "D"},
            {"item_id": "w-3", "objective": "T3", "role": "verifier", "expected_evidence": ["receipt"], "readback": "D"},
        ],
        "dependencies": ["w-1 -> w-2", "w-2 -> w-3", "w-3 -> w-1"],
    }
    res = pipeline.repair(plan_input, "Cycle in DAG")
    assert res.success is True
    assert res.tier_applied == 3
    deps = res.repaired_plan["dependencies"]
    # 2 edges kept out of 3
    assert len(deps) == 2


# ============================================================================
# TIER 4: Surgical Feedback Tests
# ============================================================================

def test_tier4_rejects_role_main_in_workitem(pipeline):
    """Test that role 'main' in WorkItem is rejected and produces Tier 4 surgical prompt."""
    plan_input = {
        "plan_id": "p-forbidden-main",
        "intent": "Proba uzycia main w zadaniu podwykonawcy",
        "completion_condition": "Done",
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "Cel zadania",
                "role": "main",  # FORBIDDEN in WorkItem
                "expected_evidence": ["receipt"],
                "readback": "Done",
            }
        ],
    }
    res = pipeline.repair(plan_input, "main role cannot be used as a child WorkItem")
    assert res.success is False
    assert res.tier_applied == 4
    assert res.repaired_plan is None
    assert res.surgical_prompt is not None
    assert "/tasks/0/role" in res.surgical_prompt
    assert "JSON Patch" in res.surgical_prompt


def test_tier4_missing_critical_fields_surgical_prompt(pipeline):
    """Test generating surgical prompt when non-auto-defaultable fields are missing or empty."""
    plan_input = {
        "plan_id": "",  # Empty plan_id
        "intent": "",   # Empty intent
        "completion_condition": "",  # Empty completion_condition
        "expected_evidence": ["receipt"],
        "tasks": [
            {
                "item_id": "w-1",
                "objective": "",  # Empty objective
                "role": "coder",
                "expected_evidence": [],  # Empty expected_evidence
                "readback": "",  # Empty readback
            }
        ],
    }
    res = pipeline.repair(plan_input, "plan_id, intent, and readback must be non-empty")
    assert res.success is False
    assert res.tier_applied == 4
    assert res.repaired_plan is None
    prompt = res.surgical_prompt
    assert prompt is not None
    assert "/plan_id" in prompt
    assert "/intent" in prompt
    assert "/completion_condition" in prompt
    assert "/tasks/0/objective" in prompt
    assert "/tasks/0/readback" in prompt


def test_tier4_unrepairable_syntax_generates_feedback(pipeline):
    """Test generating surgical feedback when raw text is unrecoverable garbage."""
    garbage = "THIS IS NOT JSON AT ALL <<??>>"
    res = pipeline.repair(garbage, "Invalid JSON input")
    assert res.success is False
    assert res.tier_applied == 4
    assert res.repaired_plan is None
    assert res.surgical_prompt is not None
    assert "THIS IS NOT JSON" in res.surgical_prompt


# ============================================================================
# Full Integration End-to-End Test
# ============================================================================

def test_full_pipeline_multi_tier_repair(pipeline):
    """Test end-to-end multi-tier repair combining syntax flaws, missing fields, alias normalization, and DAG healing."""
    messy_plan_str = """
    ```json
    {
        plan_id: 'p-multi-repair',
        intent: 'Kompleksowa naprawa z wielu warstw',
        completion_condition: 'Sukces wszystkich testow',
        'depth': '2'
        'tasks': [
            {
                'objective': 'Zbadaj biblioteki',
                'role': 'research',
                'capabilities': ['read', 'unknown_ext_cap'],
                'expected_evidence': ['receipt'],
                'readback': 'Lista bibliotek',
            }
            {
                item_id: 'w-2',
                objective: 'Napisz implementacje',
                role: 'code',
                expected_evidence: ['receipt'],
                readback: 'Kod zrodlowy',
            }
        ]
        'dependencies': [
            'w-1 -> w-2'
            'w-2 -> w-1'
            'w-1 -> phantom-task'
        ]
    }
    ```
    """
    res = pipeline.repair(messy_plan_str, "Multiple syntax and schema violations")
    assert res.success is True
    assert res.tier_applied == 3  # Highest tier applied
    repaired = res.repaired_plan

    # Verify Tier 1 repairs
    assert repaired["plan_id"] == "p-multi-repair"

    # Verify Tier 2 repairs
    assert repaired["depth"] == 2
    assert repaired["tasks"][0]["role"] == "researcher"
    assert repaired["tasks"][1]["role"] == "coder"
    assert "local" in repaired["tasks"][0]["capabilities"]
    assert "unknown_ext_cap" not in repaired["tasks"][0]["capabilities"]
    assert repaired["tasks"][0]["timeout_seconds"] == 3600
    assert repaired["tasks"][0]["side_effect"] == "read"

    # Verify Tier 3 repairs
    assert repaired["tasks"][0]["item_id"] == "w-1"
    assert "phantom-task" not in str(repaired["dependencies"])
    assert len(repaired["dependencies"]) == 1

    # Verify it instantiates a valid WorkPlan
    wp = WorkPlan.from_mapping(repaired)
    assert wp.plan_id == "p-multi-repair"
    assert len(wp.tasks) == 2
    assert wp.tasks[0].role == "researcher"
    assert wp.tasks[1].role == "coder"
