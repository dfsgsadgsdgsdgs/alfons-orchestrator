"""Versioned, fail-closed role registry shared by plugin runtime components."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping


ROLE_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
TOOL_NAME = re.compile(r"^[a-z][a-z0-9_]{0,127}$")
HOST_AUTHORITIES = frozenset({
    "root_main_tool_schema",
    "coordinator_work_item",
    "delegated_work_item",
    "researcher_read_only",
    "verifier_read_only",
    "reviewer_read_only",
    "cron_job_host",
})
DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "policy" / "example-policy.json"
ROLE_REGISTRY_SCHEMA_VERSION = "1.1.0"
CANONICAL_SOUL_SHA256 = "26e9d4fe787994be3ad1c2030f563be98f5565a90a48b6ec0d21a59559f7a73e"


@dataclass(frozen=True)
class RoleRegistrySnapshot:
    version: str
    schema_version: str
    digest: str
    roles: Mapping[str, Mapping[str, Any]]
    aliases: Mapping[str, str]
    route_aliases: Mapping[str, str]
    child_roles: frozenset[str]
    execution_roles: frozenset[str]
    selection_criteria: Mapping[str, str]
    compatible_contract_digests: frozenset[str]


def parse_role_registry(policy: Mapping[str, Any]) -> RoleRegistrySnapshot:
    """Validate role names and alias targets before exposing the snapshot."""
    registry = policy.get("role_registry")
    roles = policy.get("roles")
    if (not isinstance(registry, dict) or registry.get("schema_version") != ROLE_REGISTRY_SCHEMA_VERSION
            or not isinstance(registry.get("version"), str) or not registry["version"].strip()):
        raise ValueError("role_registry schema_version is missing or unsupported")
    if not isinstance(roles, dict) or not roles:
        raise ValueError("roles must be a non-empty mapping")
    if any(not isinstance(name, str) or not ROLE_NAME.fullmatch(name) for name in roles):
        raise ValueError("roles contains an invalid canonical role name")
    if any(not isinstance(value, dict) for value in roles.values()):
        raise ValueError("each canonical role must have a metadata object")
    for role_name, metadata in roles.items():
        permissions = metadata.get("runtime_tool_permissions")
        if not isinstance(permissions, dict) or set(permissions) != {
            "allow", "deny", "allow_from_capabilities", "host_authority"
        }:
            raise ValueError(
                f"role {role_name} runtime_tool_permissions must contain allow, deny, "
                "allow_from_capabilities, and host_authority"
            )
        allow, deny = permissions.get("allow"), permissions.get("deny")
        if any(not isinstance(items, list) for items in (allow, deny)):
            raise ValueError(f"role {role_name} runtime_tool_permissions allow and deny must be lists")
        for label, items in (("allow", allow), ("deny", deny)):
            if any(not isinstance(item, str) or not TOOL_NAME.fullmatch(item) for item in items):
                raise ValueError(f"role {role_name} runtime_tool_permissions {label} contains an invalid tool name")
            if len(set(items)) != len(items):
                raise ValueError(f"role {role_name} runtime_tool_permissions {label} contains duplicates")
        if set(allow).intersection(deny):
            raise ValueError(f"role {role_name} runtime_tool_permissions allow and deny overlap")
        if not isinstance(permissions.get("allow_from_capabilities"), bool):
            raise ValueError(f"role {role_name} runtime_tool_permissions allow_from_capabilities must be boolean")
        authority = permissions.get("host_authority")
        if not isinstance(authority, str) or authority not in HOST_AUTHORITIES:
            raise ValueError(f"role {role_name} runtime_tool_permissions host_authority is invalid")
    aliases = registry.get("aliases")
    route_aliases = registry.get("route_aliases")
    if not isinstance(aliases, dict) or not isinstance(route_aliases, dict):
        raise ValueError("role_registry aliases and route_aliases must be mappings")
    for kind, mapping in (("aliases", aliases), ("route_aliases", route_aliases)):
        for alias, target in mapping.items():
            if not isinstance(alias, str) or not ROLE_NAME.fullmatch(alias):
                raise ValueError(f"invalid {kind} key: {alias!r}")
            if alias in roles:
                raise ValueError(f"{kind} key shadows canonical role: {alias}")
            if not isinstance(target, str) or target not in roles:
                raise ValueError(f"{kind} target is not a canonical role: {target!r}")
    duplicates = set(aliases).intersection(route_aliases)
    if duplicates:
        raise ValueError(f"duplicate aliases across namespaces: {sorted(duplicates)}")
    child_roles = registry.get("child_roles")
    execution_roles = registry.get("execution_roles")
    if (not isinstance(child_roles, list)
            or any(not isinstance(role, str) for role in child_roles)
            or len(set(child_roles)) != len(child_roles)
            or any(role not in roles for role in child_roles)):
        raise ValueError("role_registry.child_roles must be a unique list of canonical roles")
    if (not isinstance(execution_roles, list)
            or any(not isinstance(role, str) for role in execution_roles)
            or len(set(execution_roles)) != len(execution_roles)
            or any(role not in child_roles for role in execution_roles)):
        raise ValueError("role_registry.execution_roles must be a unique subset of child roles")
    compatible_contract_digests = registry.get("compatible_contract_digests", [])
    if (not isinstance(compatible_contract_digests, list)
            or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in compatible_contract_digests)
            or len(set(compatible_contract_digests)) != len(compatible_contract_digests)):
        raise ValueError("role_registry.compatible_contract_digests must be unique SHA-256 values")
    selection_field = registry.get("selection_field")
    if selection_field != "objective" or any(
        not isinstance(value.get(selection_field), str) or not value[selection_field].strip()
        for value in roles.values() if isinstance(value, dict)
    ):
        raise ValueError("role_registry.selection_field must reference a non-empty role objective")
    canonical = json.dumps(policy, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    frozen_roles = MappingProxyType({name: MappingProxyType(value) for name, value in roles.items()})
    return RoleRegistrySnapshot(
        version=str(registry["version"]),
        schema_version=str(registry["schema_version"]),
        digest=hashlib.sha256(canonical).hexdigest(),
        roles=frozen_roles,
        aliases=MappingProxyType(dict(aliases)),
        route_aliases=MappingProxyType(dict(route_aliases)),
        child_roles=frozenset(child_roles),
        execution_roles=frozenset(execution_roles),
        selection_criteria=MappingProxyType({name: value[selection_field] for name, value in roles.items()}),
        compatible_contract_digests=frozenset(compatible_contract_digests),
    )


def load_role_registry_snapshot(registry_path: str | Path | None = None) -> RoleRegistrySnapshot:
    """Read every call so reloads and new sessions observe registry changes."""
    path = Path(registry_path) if registry_path is not None else DEFAULT_POLICY_PATH
    try:
        policy = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load role registry policy: {path}") from exc
    if not isinstance(policy, dict):
        raise ValueError("role registry policy root must be an object")
    if registry_path is None:
        # Runtime authority is tied to the installed source, not a digest
        # supplied by a mutable policy file. Explicit paths are for policy
        # inspection/compilation, not the default live authority.
        source = policy.get("source")
        if (
            not isinstance(source, dict)
            or policy.get("policy_id") != "alfons-orchestrator.public-example.v1"
            or source.get("path") != "EXAMPLE_CONTRACT.md"
            or source.get("sha256") != CANONICAL_SOUL_SHA256
        ):
            raise ValueError("runtime role registry is not bound to canonical SOUL")
        soul_path = path.parent / "EXAMPLE_CONTRACT.md"
        try:
            with soul_path.open("rb") as stream:
                raw = stream.read(4096)
        except OSError as exc:
            raise ValueError("canonical SOUL unavailable") from exc
        if hashlib.sha256(raw).hexdigest() != CANONICAL_SOUL_SHA256:
            raise ValueError("canonical SOUL content mismatch")
    return parse_role_registry(policy)


def resolve_role(value: Any, snapshot: RoleRegistrySnapshot | None = None) -> str:
    """Resolve a canonical role or explicitly registered alias; unknown fails closed."""
    current = snapshot or load_role_registry_snapshot()
    role = str(value or "").strip().lower().replace("-", "_")
    if role in current.roles:
        return role
    return current.aliases.get(role, current.route_aliases.get(role, ""))
