---
title: Adopt CLAUDE.md as the AI context file for project continuity
date: 2026-08-23
status: accepted
---

# ADR: Adopt CLAUDE.md as the AI context file for project continuity

## Context

Project knowledge was scattered across dated Markdown docs (`README.md`, `doc/codebase_overview.md`, `doc/ethernet_setup.md`, `doc/real_ur5_ts_ibvs_situation.md`, `doc/qmm_mpc_real_debug_2026-05-11.md`, `doc/tp_ud_ibvs_comparison.md`, conversation handoffs, and the TS-PDC-LMI derivation). Each new AI-assisted session required re-explaining the project state, and critical constraints (real UR5 vs simulated UR5e, camera extrinsic sensitivity, matched-conditions controller comparison) risked being violated by an assistant lacking that context.

## Decision

Create `CLAUDE.md` at the root of the Obsidian vault as the single AI context entry point, structured on the second-brain template: Project summary, Tech Stack table, a **Current State** section (Working / Broken / Focus, with a "last updated" date to refresh after every break), **Key Decisions** that are settled and not to be reopened, a **File Map** of the repository and vault, and **Do Not** rules. Content was synthesized from the existing project-state docs rather than written from scratch, so the file reflects the actual state as of 2026-08-23.

## Consequences

- Any AI session (or human returning after a break) can re-orient from one file instead of nine scattered docs.
- The Current State section must be updated on every return/handoff, or the file silently rots and becomes misleading.
- Do Not rules encode hard-won constraints (UR5 ≠ UR5e on real hardware, extrinsic assumptions, matched Ts/depth for controller comparisons), reducing the risk of an assistant re-introducing known mistakes.
- CLAUDE.md duplicates information held in `doc/`; the source docs remain authoritative for detail, and CLAUDE.md links/points rather than replaces them.
- Follow-up: keep vault templates (`_template-adr.md`, `_template-bug.md`, `_template-spec.md`) aligned with this workflow and log decisions like this one in `decisions/`.
