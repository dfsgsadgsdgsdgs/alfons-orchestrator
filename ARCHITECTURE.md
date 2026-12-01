# Architecture and implementation scope

Alfons is a custom orchestration plugin for Nous Research's Hermes Agent. The larger implementation extends Hermes' existing agent lifecycle, delegation runtime and tool registry. Hermes supplies the agent execution engine; Alfons supplies structured planning, role policy, routing and evidence-oriented coordination. The local installation also contains host-side changes required by the full integration.

```mermaid
flowchart TD
    A[User request] --> B[Hermes agent lifecycle]
    B --> C[Alfons turn classification and planning]
    C --> D[WorkPlan validation and repair]
    D --> E[Host admission and WorkOrder]
    E --> F[Role and model routing]
    F --> G[Delegated Hermes agents]
    G --> H[Host tool registry and permission checks]
    H --> I[Tool results and evidence collection]
    I --> J[Completion and progress checks]
    J --> B
    K[Memory and context services] -. scoped context .-> C
    K -. scoped context .-> G
```

This diagram describes the larger implementation's intended execution path, including host integration that is not shipped in this repository. It does not imply a completed end-to-end acceptance test.

| Area | Larger implementation (source-inspected) | Portfolio edition |
| --- | --- | --- |
| Routing | Role-specific model selection, qualification checks, fallback handling and execution trace metadata. | Role resolution and policy schema; no provider routing or model configuration. |
| Roles | Main, coordinator and specialist roles with role contracts and host-materialized capability limits. | `role_registry.py`, `runtime_permissions.py`, synthetic role policy. |
| Delegation | WorkPlan admission, host-issued WorkOrders, child execution and result reconciliation through Hermes delegation. | `turn_frame.py`, `plan_repair.py`; validation and proposed repair only. |
| Memory and continuity | Role-aware knowledge context, scoped memory access, hard-constraint retention and host-managed context/continuation handling. | Turn contracts and response-quality helpers; no memory service, persistent state or private memory content. |
| Tool execution | Pre/post tool hooks, execution middleware, role-specific schema restrictions and evidence receipts around Hermes' actual tool runtime. | Permission resolver, deterministic evidence predicates and timing helpers; no live tool dispatch or interception. |
| Reliability | Plan repair, evidence-aware completion checks, progress monitoring, circuit breaking and escalation. | Plan repair, `resilience.py`, `criterion_oracles.py`, `quality.py`, `host_timing.py`; no native completion or persistence integration. |

## Host boundary

The larger plugin registers lifecycle hooks and a `delegate_task` entry point. Its host integration binds child work to an admitted mandate, narrows the available tool surface and associates execution results with evidence. Provider calls, actual tool dispatch, persistent memory, and native receipt authentication depend on the host. A model's assertion of success alone does not establish that work occurred.

The portfolio adapter instead registers two read-only tools: `alfons_validate_plan` and `alfons_repair_plan`. Neither launches a child agent, invokes a provider, changes a file, or grants permission to run a proposed plan. The standalone example exercises actual extracted planning and permission-resolution code with synthetic input.

## Qualification status

The larger system has implemented source paths for the components described above, and controlled qualification work has been conducted separately. Full live acceptance across all roles, mixed tool workflows, memory continuity and external delivery remains incomplete. This repository does not include that host integration or its private qualification artifacts. Its verified scope is the offline demonstration and unit tests documented in [VALIDATION.md](VALIDATION.md). Source provenance and adaptations are recorded in [PROVENANCE.json](PROVENANCE.json).
