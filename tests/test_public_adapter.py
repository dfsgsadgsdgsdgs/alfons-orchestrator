import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime_permissions import effective_role_tool_allow
from role_registry import load_role_registry_snapshot


def load_adapter():
    spec = importlib.util.spec_from_file_location("alfons_demo", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_registration_and_validation():
    tools = {}
    class Context:
        def register_tool(self, **kw):
            tools[kw['name']] = kw['handler']
    load_adapter().register(Context())
    assert set(tools) == {'alfons_validate_plan', 'alfons_repair_plan'}
    plan = json.loads((ROOT / 'examples' / 'plan.json').read_text(encoding='utf-8'))
    result = json.loads(tools['alfons_validate_plan']({'plan': plan}))
    assert result['valid'] is True and result['executed'] is False
    assert len(result['plan_digest']) == 64
    plan['depth'] = 999
    assert json.loads(tools['alfons_validate_plan']({'plan': plan})) == {'valid': False, 'executed': False}


def test_repair_is_only_a_proposal():
    plan = json.loads((ROOT / 'examples' / 'plan.json').read_text(encoding='utf-8'))
    result = json.loads(load_adapter().repair_plan({'plan_json': json.dumps(plan)}))
    assert result['valid'] is True and result['executed'] is False
    assert result['tier'] == 0
    assert result['proposed_plan']['plan_id'] == plan['plan_id']
    repaired = json.loads(load_adapter().repair_plan({'plan_json': str(plan)}))
    assert repaired['valid'] is True and repaired['executed'] is False
    assert repaired['tier'] == 1
    assert repaired['proposed_plan']['plan_id'] == plan['plan_id']


def test_permissions_fail_closed():
    snapshot = load_role_registry_snapshot()
    registry = {'local': ['read_file', 'write_file', 'terminal']}
    assert effective_role_tool_allow('researcher', ['local'], registry, snapshot=snapshot) == {'read_file'}
    assert effective_role_tool_allow('unknown', ['local'], registry, snapshot=snapshot) == set()
    assert effective_role_tool_allow('main', ['local'], registry, snapshot=snapshot) == set()
