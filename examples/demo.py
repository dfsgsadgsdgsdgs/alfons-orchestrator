"""Run the public orchestration core against a synthetic plan; no provider."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from plan_repair import PlanRepairPipeline
from runtime_permissions import effective_role_tool_allow
from turn_frame import WorkPlan


def main():
    raw = json.loads((ROOT / 'examples' / 'plan.json').read_text(encoding='utf-8'))
    plan = WorkPlan.from_mapping(raw)
    repaired = PlanRepairPipeline().repair(str(raw), 'Invalid JSON quoting')
    registry = {'local': ['read_file', 'write_file', 'terminal']}
    allowed = effective_role_tool_allow('researcher', ['local'], registry)
    if not repaired.success or WorkPlan.from_mapping(repaired.repaired_plan) != plan:
        raise RuntimeError('Synthetic plan repair did not preserve the plan')
    print(json.dumps({'plan_id': plan.plan_id, 'plan_digest': plan.audit_digest(),
                      'tasks': len(plan.tasks), 'repair_tier': repaired.tier_applied,
                      'researcher_allowed': sorted(allowed), 'executed': False}, indent=2))


if __name__ == '__main__':
    main()
