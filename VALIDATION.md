# Validation record

Date: 2026-12-01. Validation of the extracted portfolio edition in a local test environment.

## Source comparison

The installed Alfons plugin and the separately staged revision-2 candidate both declare version 2.0.0. Their main module is byte-identical (SHA-256 recorded in `PROVENANCE.json`). Fourteen of the fifteen top-level Python files match; `progress_tracker.py` differs. This establishes source equivalence of the selected modules, not end-to-end equivalence of the installed runtime and the staged candidate. The original source repository contains modifications relative to its Git HEAD. The original candidate qualification is not transferred to this extraction.

Seven of the eight selected modules are byte-identical to their source; the role registry has a documented adaptation for the synthetic public contract. Source hashes are recorded in `PROVENANCE.json`. The remaining production hook adapter, modified Hermes host, service-specific integrations and state are excluded.

## Offline validation

- `python -B examples/demo.py`: exit 0. One synthetic work item, tier-1 repair, researcher allowed only `read_file`, no execution.
- `python -B -m pytest -q -p no:cacheprovider` using an existing managed test interpreter: **50 passed in 0.84s**, exit 0. Forty-seven inherited unit tests (plan repair and resilience) and three portfolio adapter/permission tests. The system interpreter did not have pytest installed; no dependencies were installed into production.
- Initial adapter test exposed a valid-plan no-op being misclassified as a repair failure (49 passed, one failed). Adapter now explicitly returns tier 0 for already-valid plans and exercises tier 1 for malformed quoting. All tests passed afterward.
- Static checks parsed the Python files and scanned exported text for common credential patterns, personal paths, email addresses, IP addresses and long standalone numeric identifiers. Only public upstream URLs were identified for URL review. Pattern checks reduce exposure risk but are not proof that all confidential or third-party material has been identified.

## Limits

The adapter registration was tested through a small test context; a live Hermes plugin load and native host execution were not tested. No model provider, gateway, OSB, credentials, private configuration, databases or conversation history were used. A full production acceptance claim would be unjustified. The upstream MIT notice does not automatically assign a new license to the custom plugin.
