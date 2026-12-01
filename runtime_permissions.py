"""Fail-closed role permission resolution over caller-owned tool registries.

The module deliberately has no tool catalogue of its own. Callers supply
capability-to-tool-name mappings materialized from the active core registry;
role metadata can narrow that surface only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

try:
    from .role_registry import RoleRegistrySnapshot, load_role_registry_snapshot, resolve_role
except ImportError:  # loaded as a plugin module without package context
    from role_registry import RoleRegistrySnapshot, load_role_registry_snapshot, resolve_role


def _names(value: Any) -> set[str] | None:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        return None
    names = {str(item).strip().lower() for item in value}
    if any(not name for name in names):
        return None
    return names


def effective_role_tool_allow(
    role: Any,
    capabilities: Any,
    capability_tool_names: Mapping[str, Iterable[str]],
    host_tool_names: Iterable[str] | None = None,
    *,
    snapshot: RoleRegistrySnapshot | None = None,
) -> frozenset[str]:
    """Resolve names allowed by role ∩ capabilities ∩ host-materialized tools.

    `capability_tool_names` contains actual tool names materialized by the
    caller from its current capability/toolset registry. Exact `allow` entries
    are additive, but still need a matching capability whenever capabilities
    were supplied. `deny` always wins. Host authority labels are descriptive;
    they never grant tools. For root/cron calls, pass host_tool_names to impose
    the host-owned schema/job surface as an additional intersection.
    """
    try:
        current = snapshot or load_role_registry_snapshot()
        canonical = resolve_role(role, current)
        if not canonical or canonical not in current.roles:
            return frozenset()
        permissions = current.roles[canonical].get("runtime_tool_permissions")
        if not isinstance(permissions, Mapping):
            return frozenset()
        caps = _names(capabilities)
        host_names = _names(host_tool_names) if host_tool_names is not None else None
        if caps is None or (host_tool_names is not None and host_names is None):
            return frozenset()
        authority = permissions.get("host_authority")
        host_only_authorities = {"root_main_tool_schema", "cron_job_host"}
        if authority in host_only_authorities and host_tool_names is None:
            return frozenset()
        if not caps and authority not in host_only_authorities:
            return frozenset()
        if any(cap not in capability_tool_names for cap in caps):
            return frozenset()

        allowed = set(permissions["allow"])
        if permissions["allow_from_capabilities"]:
            for cap in caps:
                tools = _names(capability_tool_names[cap])
                if tools is None:
                    return frozenset()
                allowed.update(tools)

        # Even exact names must be represented by at least one capability's
        # current core registry when the caller supplied capabilities.
        if caps:
            capability_names: set[str] = set()
            for cap in caps:
                tools = _names(capability_tool_names[cap])
                if tools is None:
                    return frozenset()
                capability_names.update(tools)
            allowed.intersection_update(capability_names)

        denied = set(permissions["deny"])
        if caps:
            allowed.intersection_update(capability_names)
        if host_names is not None:
            allowed.intersection_update(host_names)
        elif not caps:
            # Exact-only roles with no capability context must prove their
            # scope through a host-owned materialized schema.
            return frozenset()
        return frozenset(allowed - denied)
    except (KeyError, TypeError, ValueError, OSError, AttributeError):
        return frozenset()


def role_tool_allowed(
    role: Any,
    tool_name: str,
    capabilities: Any,
    capability_tool_names: Mapping[str, Iterable[str]],
    host_tool_names: Iterable[str] | None = None,
    *,
    snapshot: RoleRegistrySnapshot | None = None,
) -> bool:
    """Return whether a single tool survives all role and host intersections."""
    name = str(tool_name or "").strip().lower()
    if not name:
        return False
    return name in effective_role_tool_allow(
        role,
        capabilities,
        capability_tool_names,
        host_tool_names,
        snapshot=snapshot,
    )
