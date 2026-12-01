# Alfons Orchestrator

An experimental orchestration layer developed for [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research. This portfolio edition extracts the orchestration core from a larger custom integration and exposes two deterministic, read-only Hermes tools for validating and repairing proposed delegation plans.

## What this project demonstrates

- Structured turn, work-item and work-plan contracts, with bounded delegation and evidence receipt types.
- Four-tier plan repair: syntax recovery, schema normalization, dependency graph repair and surgical feedback.
- Versioned role registry and fail-closed permission resolution against caller-supplied capabilities and tool registries.
- Deterministic evidence predicates, circuit breaking, escalation, response quality and host timing envelopes.

The original orchestration modules are retained; the role registry is bound to a synthetic demonstration contract. The original host integration is not included. `PROVENANCE.json` records source hashes and adaptations.

See [Architecture and implementation scope](ARCHITECTURE.md) for how role routing, delegation, memory and tool execution fit into the larger Hermes integration, and which components are included and qualified in this edition.

## Run offline

With Python 3.11+ and pytest installed in your own test environment:

```sh
python -B examples/demo.py
python -m pytest -q -p no:cacheprovider
```

The demo needs no model provider, API key, personal database or network connection. `examples/plan.json` is a synthetic work plan.

## Hermes integration

This edition has an optional `register(ctx)` adapter using the documented Hermes plugin tool registration interface. Place the reviewed repository files in a disposable profile's `plugins/alfons-orchestrator` folder and consult `examples/config.example.yaml` and the [Hermes plugin guide](https://github.com/NousResearch/hermes-agent/tree/main/website/docs/developer-guide/plugins). Enable the plugin and its `alfons_portfolio` toolset as appropriate for the installed host version. The tools are `alfons_validate_plan` and `alfons_repair_plan`. They only return validation results or proposed repairs; they do not execute tasks or confer authorization.

## Scope and limitations

This is a source-derived portfolio demonstration, not the complete production concierge, a standalone model, or a full Hermes fork. The private runtime uses additional custom host integration, which is deliberately excluded. No live model, gateway, Telegram, memory service or native MCP operation is included or qualified here. The sample role policy is illustrative; it does not enforce permissions in an external host unless the host explicitly integrates the permission resolver. Timing helpers and evidence types are building blocks, not proof of end-to-end execution. See `VALIDATION.md` for the actual test scope.

## Attribution and licensing

Hermes Agent is developed by Nous Research and distributed under the MIT license; its notice is retained in `third_party/HERMES-LICENSE.txt`. The custom Alfons sources originate from a separate local plugin repository. The public adapter and sample policy were prepared specifically for this portfolio. Hermes's license remains applicable to the upstream work; this portfolio does not assign a new license or grant additional redistribution rights for custom Alfons code.
