"""Read-only Hermes adapter for the public Alfons orchestration core."""
import json

try:
    from .turn_frame import WorkPlan
    from .plan_repair import PlanRepairPipeline
except ImportError:
    from turn_frame import WorkPlan
    from plan_repair import PlanRepairPipeline


def validate_plan(args, **kwargs):
    """Validate a proposed plan; never dispatch it."""
    try:
        plan = WorkPlan.from_mapping(args.get("plan"))
        return json.dumps({"valid": True, "plan_digest": plan.audit_digest(),
                           "task_count": len(plan.tasks), "executed": False})
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return json.dumps({"valid": False, "executed": False})


def repair_plan(args, **kwargs):
    """Return a proposed structural repair, never an execution grant."""
    if not isinstance(args, dict):
        return json.dumps({"valid": False, "executed": False})
    raw = args.get("plan_json")
    if not isinstance(raw, str) or len(raw) > 32768:
        return json.dumps({"valid": False, "executed": False})
    # A structurally valid input has nothing to repair; the original pipeline
    # deliberately reports failure when no corrective step was applied.
    try:
        existing = WorkPlan.from_mapping(json.loads(raw))
    except (ValueError, TypeError, KeyError, RecursionError):
        existing = None
    if existing is not None:
        return json.dumps({"valid": True, "executed": False, "tier": 0,
                           "proposed_plan": existing.as_dict()})
    try:
        result = PlanRepairPipeline().repair(raw, "Invalid plan")
    except (ValueError, TypeError, KeyError, RecursionError):
        return json.dumps({"valid": False, "executed": False})
    if not result.success:
        return json.dumps({"valid": False, "executed": False, "tier": result.tier_applied})
    try:
        plan = WorkPlan.from_mapping(result.repaired_plan)
    except (ValueError, TypeError, KeyError, RecursionError):
        return json.dumps({"valid": False, "executed": False, "tier": result.tier_applied})
    return json.dumps({"valid": True, "executed": False, "tier": result.tier_applied,
                       "proposed_plan": plan.as_dict()})


def register(ctx):
    for name, description, prop, schema, handler in (
        ("alfons_validate_plan", "Validate a bounded orchestration plan without executing it.",
         "plan", {"type": "object"}, validate_plan),
        ("alfons_repair_plan", "Propose a structural repair without authorizing or executing a plan.",
         "plan_json", {"type": "string", "maxLength": 32768}, repair_plan),
    ):
        ctx.register_tool(name=name, toolset="alfons_portfolio", handler=handler,
                          schema={"name": name, "description": description,
                                  "parameters": {"type": "object", "properties": {prop: schema},
                                                 "required": [prop], "additionalProperties": False}},
                          description=description)
