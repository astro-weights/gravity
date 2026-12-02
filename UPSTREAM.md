# Upstream

gravity is built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, Copyright (c) 2023-2026 The ggml authors). Its full history is kept in this repository.

## Base

| | |
|---|---|
| Upstream tag | `v1.0.0` (upstream build `b12359`) |
| Upstream commit | `b1b770d90d94cad9e9ea5b993bdbc383a522fb28` (2026-11-13) |
| Imported | 2026-11-19 |

## What changed at import

- `.github/workflows/` removed. Upstream's workflows target upstream's runners, release channels and self-hosted machines, and would spend this repository's Actions minutes. gravity's own workflows replace them.
- `UPSTREAM.md` added.
- Later (2026-11-20): upstream's `.github/actions/` removed (used only by its workflows). Kept and adapted: the three bug templates (upstream links and AI-output rule removed, backends trimmed, upstream-check field added) and `.github/labeler.yml` (gravity's backends and area labels, run by `labeler.yml` workflow). Replaced: research/refactor/enhancement templates and the PR template (they pointed at upstream's discussions and guidelines). `SECURITY.md` gained a gravity reporting note at the top.

Nothing else differs from the upstream tag. `LICENSE`, `AUTHORS`, `licenses/` and the licence files under `vendor/` and `gguf-py/` are kept unchanged, and must stay so in every file that comes from upstream.

## Rebase policy

Decision 2026-12-01: no full rebase now. gravity stays on the `v1.0.0` base and picks only upstream security fixes and bug fixes onto it. A full rebase to a newer upstream release is its own later gravity release, made under the rules below. (When this was decided, upstream `master` was more than 360 commits ahead, and a trial merge had 10 real conflicts, the worst in the MoE cache and in server slot scheduling.)

Picking an upstream fix onto the base:

- Only security fixes, and bug fixes that affect what gravity ships or a model the gravity docs use. No features.
- One commit per upstream fix, keeping upstream's commit message and author.
- List it in the table below and in the CHANGELOG entry of the release that ships it.

| Upstream fix | Upstream commit | gravity commit | Merged | gravity release |
|---|---|---|---|---|
| #32237: convert the Granite Vision text model when `text_config` has no `architectures` | `3549c274d` | `214b52c8e` | 2026-11-30 | 0.1.2 |
| #32232: Gemma 4 thought also ends at `<\|tool_call>` | `1c2adc75f` | `763da2f1a` | 2026-11-30 | 0.1.2 |

Moving the base (a full rebase):

- Move the base only to an upstream `v*` release, never to an hourly `b*` build.
- At most once a month, or sooner for a security fix.
- Each move is its own pull request: rebase gravity's commits onto the new tag, update the Base table above, attach the latest drift report, and pass CI on Linux and macOS before merge.
- After each move, look at the open Dependabot alerts. Upstream's Python and web UI manifests come along with the code but are not in the gravity release (the macOS tarball holds 3 static C++ binaries and licences). Dismiss alerts on those manifests as "not used"; fix any alert on something gravity ships.
- gravity's own changes stay as separate commits on top of the base, so each rebase shows exactly what gravity adds.

## Drift report

A weekly workflow reports how far the base is behind upstream's newest `v*` release and `master`, and which upstream changes touch files gravity has changed.

## Telemetry

gravity must not send telemetry. Check each rebase for upstream changes that add any, and remove or disable them.
