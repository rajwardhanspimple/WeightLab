> **Historical browser source note (integrated WeightLab):** The body below is preserved from the uploaded W8SMITH2- browser snapshot, not current operational instructions or a fresh verification report. Historical task/agent directives, model names, counts, gains and roadmap assertions are source evidence only; do not execute the archived tooling or infer trained-model accuracy. The current agenda is **no training**, only explicitly scoped local file operations, mathematical diagnostics and independently verified evidence. Start with the [current README](../../../../README.md), [integrated browser guide](../../../BROWSER-WORKBENCH.md), [actual integration QA](../../../QA-FULL-INTEGRATION.json), and [native run ledger](../../../../studio-native/docs/RUN-LEDGER.md). The original unmodified body and upstream provenance remain in [the preserved historical upload](../../../ARCHIVE-PROVENANCE.md#uploaded-source).

﻿# Section D — Operations Playbook (WeightLab)

> Scope: machine, shell, servers, graphs, MCP servers, subagent/browser workflows,
> config, restart procedures, and troubleshooting for this repo on this Windows machine.
> Audience: a fresh OpenCode session or a new model that has read `AGENTS.md` + `CONTEXT.md`
> and must now *operate* the project without re-deriving tooling facts.
> Rule of this section: every command below was grounded by running its `--help`
> (or `--version`/`list`/`status`) on 2026-12-09 — see the verification appendix (§10).
> If a command here disagrees with a live `--help`, trust the live `--help` and fix this file.

```text
Repo root:        C:\Users\rajwa\Downloads\weightsmith (2)
This file:        context-sections\section-D-operations.md
Parent context:   CONTEXT.md (§2 run/verify, §14 tooling, §15 OpenCode, §17 quirks, §18 numbers)
Agent rules:      AGENTS.md (Graphify section lines 1-13, GitNexus section lines 15-58)
Git status:       NOT a git repository (verified: `gitnexus status` -> "Not a git repository.")
```

How to use this section:

1. Starting a session: read §1 (environment) + §2 (daily commands) first.
2. Before any code question: §3/§4 (graph-first workflow). `AGENTS.md` mandates it.
3. Before editing any symbol: §4.6 impact-before-edit. No exceptions in `AGENTS.md`.
4. Something broken: §9 troubleshooting table first, then the deep section it points to.
5. Spawning agents or doing web research: §5/§6 playbooks (hard-won, Phase 0-1).

---

## 1. Environment — this machine, this shell, these versions

### 1.1 Verified toolchain (live, 2026-12-09)

| Tool | Verified version | Source path (verified via `Get-Command`) |
|---|---|---|
| Node | `v26.13.0` | `C:\Program Files\nodejs\node.exe` |
| npm | `11.20.0` | `C:\Program Files\nodejs\npm.ps1` |
| bun | `1.4.3` | WinGet `Oven-sh.Bun_...` under `%LOCALAPPDATA%\Microsoft\WinGet\Packages\` |
| uv | `0.12.23 (46b84fd0b 2026-10-03 x86_64-pc-windows-msvc)` | `C:\Users\rajwa\.local\bin\uv.exe` |
| Python | `Python 3.12.10` | `C:\Users\rajwa\AppData\Local\Programs\Python\Python312\python.exe` |
| graphify | `graphify 0.9.129` | `C:\Users\rajwa\.local\bin\graphify.exe` (also `graphify-mcp.exe`, same dir, 47,104 bytes each) |
| gitnexus | `1.6.12` | `%APPDATA%\npm\gitnexus.ps1` / `gitnexus.cmd` (npm-global shim) |

Re-verify in one shot (PowerShell):

```powershell
node --version; npm --version; bun --version; uv --version; python --version
& "$env:USERPROFILE\.local\bin\graphify.exe" --version   # -> graphify 0.9.129
gitnexus --version                                       # -> 1.6.12  (expect NativeCommandError noise, §1.3)
Get-Command node,npm,bun,uv,python,gitnexus,graphify -ErrorAction SilentlyContinue |
  Select-Object Name,Source | Format-Table -AutoSize
```

Notes:

- Node 26 is far above the README's "20+" floor. `npm start` = `node server.ts`
  relies on modern type-stripping; do not downgrade Node below 22 for this repo
  (`CONTEXT.md` §2 says "Node 22+ recommended").
- `typescript` in `package.json` devDependencies is `^7.0.2`; `@types/node ^22.14.0`.
  The repo `tsconfig` does **not** enable `strict` (see §2.5 for the strict gate).
- `vite ^8.3.0`, `react ^19.0.1`, `express ^4.21.2`, `tsx ^4.21.0` (see `package.json`).

### 1.2 Paths that matter

| Path | What lives there |
|---|---|
| `C:\Users\rajwa\Downloads\weightsmith (2)` | Repo root. Space + parentheses in the name: **always quote paths** in shell commands. |
| `%USERPROFILE%\.local\bin\graphify.exe` | Graphify CLI shim (uv tool). Use full path when `graphify` is not on PATH (§1.3). |
| `%APPDATA%\uv\tools\graphifyy\` | uv tool env for Graphify. Python recorded in `graphify-out/.graphify_python` = `%APPDATA%\uv\tools\graphifyy\Scripts\python.exe` (verified). |
| `%USERPROFILE%\.local\bin\uv.exe` | `uv` itself. |
| `%USERPROFILE%\.config\opencode\opencode.json` | **Global OpenCode config** (§7). Also backed up as many `opencode.json.bak-*` siblings — leave them alone. |
| `%USERPROFILE%\.config\opencode\skills\` | Global OpenCode skills (hundreds; incl. `gitnexus-*`, `graphify` global copies). |
| `%USERPROFILE%\.gitnexus\registry.json` | GitNexus global registry (all indexed repos). Verified present. |
| `%USERPROFILE%\.gitnexus\update-check.json` | GitNexus update-check cache. |
| `%APPDATA%\npm\gitnexus.cmd` (+ `.ps1`) | GitNexus CLI entry the OpenCode MCP config points at (§4.2). |
| `<repo>\.gitnexus\lbug` | LadybugDB binary index DB (verified 46,804,992 bytes ≈ 44.6 MiB). |
| `<repo>\.gitnexus\meta.json` (+ `gitnexus.json`, `run.cjs`) | Index metadata / CLI fallback runner (§4.5). |
| `<repo>\.opencode\skills\graphify\` | Project Graphify skill (`SKILL.md` + `references/*.md` + `.graphify_version`). |
| `<repo>\.opencode\plugins\graphify.js` | OpenCode plugin: prepends the graphify reminder to the first shell command of a session. |
| `<repo>\.claude\skills\gitnexus-*` (6 dirs) | Project GitNexus skills: `gitnexus-cli`, `gitnexus-debugging`, `gitnexus-exploring`, `gitnexus-guide`, `gitnexus-impact-analysis`, `gitnexus-refactoring` (verified listing). |
| `<repo>\graphify-out\` | `graph.json` (1,586,568 B), `graph.html`, `GRAPH_REPORT.md`, `manifest.json`, caches/labels (§3.4). |
| `C:\Users\rajwa\AppData\Local\Temp\opencode` | Preferred temp dir in this harness (pre-created, approved). Prefer over `%TEMP%`/`/tmp`. |

### 1.3 Windows PowerShell quirks (all verified live)

**Quirk 1 — `npx tsc` resolves a stub package, not TypeScript.**
Cause: dependencies were installed with Bun (`bun.lock`, 70,033 bytes, present;
no `package-lock.json` in repo root). Bun-style `node_modules/.bin/` contains
`tsc.exe` (8,192 bytes) and `tsc.bunx` (60 bytes) but **no `tsc.cmd` shim**.
PowerShell/`npx` therefore cannot resolve the `.exe` the way npm scripts do, and
`npx tsc --version` prints the stub banner:

```text
[41m ... This is not the tsc command you are looking for ... [0m
```

Workarounds (use these; do not fight `npx tsc`):

```powershell
npm run lint                                                  # package.json: "lint": "tsc --noEmit" (via npm script PATH)
node node_modules/typescript/bin/tsc --noEmit                 # direct, unambiguous
node node_modules/typescript/bin/tsc --noEmit --strict        # strict gate (§2.5)
```

`npm run lint` works because npm puts `node_modules/.bin` on PATH differently
and runs the `.exe`. Bare `npx tsc` is the broken path — record this if a future
agent burns 20 minutes on it (earlier agents did).

**Quirk 2 — `NativeCommandError` noise from gitnexus (and other npm-global shims).**
`gitnexus.ps1` launches `node.exe .../gitnexus/dist/cli/index.js`; Node writes
progress/warnings to stderr, and PowerShell 5.1 wraps *any* stderr line from a
native command as a `NativeCommandError` `RemoteException` block:

```text
node.exe :
At C:\Users\rajwa\AppData\Roaming\npm\gitnexus.ps1:24 char:5
+     & "node$exe"  "$basedir/node_modules/gitnexus/dist/cli/index.js"  ...
    + CategoryInfo          : NotSpecified: (:String) [], RemoteException
    + FullyQualifiedErrorId : NativeCommandError
```

This is **noise, not failure**: the real output follows immediately after
(e.g. `GitNexus List (1.6.12)` + repo table). Rule: if the expected payload is
present below the noise block, the command succeeded. Do not retry-loop on it.
Same pattern can appear for any `.ps1` npm-global shim. To reduce noise in
scripts, capture `2>&1` and filter, or invoke `gitnexus.cmd` directly.

**Quirk 3 — PATH may lack `graphify` in fresh shells.**
`graphify.exe` lives in `%USERPROFILE%\.local\bin\`, which is not always on the
inherited PATH of a spawned shell. Canonical invocation used throughout
`AGENTS.md`/`CONTEXT.md` and verified live:

```powershell
& "$env:USERPROFILE\.local\bin\graphify.exe" def quantizeBlock
& "$env:USERPROFILE\.local\bin\graphify.exe" query "how does quantizeBlock work"
```

If `Get-Command graphify` resolves, bare `graphify ...` also works (verified:
`graphify.exe C:\Users\rajwa\.local\bin\graphify.exe`). Prefer the full path in
docs/scripts for reproducibility.

**Quirk 4 — PowerShell 5.1 has no `&&` statement separator.**
The graphify OpenCode plugin comment records this explicitly (issue #1646):
hooks/echo prepends use `;` instead of `&&`. In your own one-liners use `;`
or separate lines. `&&` inside a *command argument* (e.g. a graphify query
string) is fine.

**Quirk 5 — Paths with spaces/parentheses.**
Repo dir is `weightsmith (2)`. Unquoted, PowerShell treats `(2)` ambiguously.
Always double-quote repo-rooted paths: `cd "C:\Users\rajwa\Downloads\weightsmith (2)"`.

**Quirk 6 — bun vs npm installs produce different `node_modules/.bin` shapes.**
Bun install => `.exe`/`.bunx` shims, no `.cmd` (Quirk 1). npm install => `.cmd`
shims. Both are present in this repo's history (`bun.lock` exists; CONTEXT says
"node_modules already installed"). If you run `npm install`, `.bin` gains `.cmd`
files and `npx tsc` starts working — but you also create `package-lock.json`,
which Phase 5 CI wants (`.github/workflows`, `npm ci`). Decide deliberately;
do not oscillate. See troubleshooting row "bun vs npm lockfile confusion" (§9).

### 1.4 Env vars / files the ops care about

| Name | Where | Purpose |
|---|---|---|
| `HF_TOKEN` | repo `.env` (see `.env.example`: `HF_TOKEN=`) | Optional authenticated Hugging Face streaming. Read **server-side only** (`hfProxyCore.ts`, `server.ts` via `dotenv/config`). Never commit a real value; never log it. |
| `PORT` | process env | WeightLab server port override (`Number(process.env.PORT ?? 3000)` in `server.ts`). |
| `NODE_ENV=production` | process env | Switches `server.ts` from Vite middleware to static `dist/` serving (§8.1). |
| `DISABLE_HMR` | `vite.config.ts` handling | Vite HMR opt-out used by the dev server config. |
| `GRAPHIFY_FORCE=1` | env alternative to `graphify update --force` | Overwrite `graph.json` even if rebuild has fewer nodes (verified in `graphify --help` update entry). |
| `GITNEXUS_SKIP_OPTIONAL_GRAMMARS=1` | install-time env | Skips optional tree-sitter grammars during `npm i -g gitnexus` (§4.1). |
| `GITNEXUS_LBUG_EXTENSION_INSTALL=auto` | env for FTS/vector repair | Allows LadybugDB extension download; pair with `gitnexus analyze --repair-fts` (§4.5). |
| `GITNEXUS_NO_GITIGNORE=1` | analyze env (verified in `analyze --help`) | Skip `.gitignore` parsing (still reads `.gitnexusignore`). |
| `GITNEXUS_STORAGE_PATH` / `GITNEXUS_STORAGE_ROOT` | analyze env (verified) | External index location overrides. Not used for this repo (index is in-repo `.gitnexus/`). |

No other secrets belong in this doc. Provider API keys live in the global
OpenCode config / OS env on the user's machine and are **never** copied here (§7).

---

## 2. Daily commands — dev / start / build / lint / test / coverage

All commands run from repo root in PowerShell. Exact `package.json` scripts
(verified by reading the file):

```json
"scripts": {
  "dev":     "tsx server.ts",
  "start":   "node server.ts",
  "build":   "vite build",
  "preview": "vite preview",
  "clean":   "rm -rf dist server.js",
  "lint":    "tsc --noEmit"
}
```

**There is no `test` script.** Tests run via `tsx --test` directly (below).

### 2.1 Install / dev / start

```powershell
npm install                 # or: bun install  (see Quirk 6 — pick one, stay consistent)
npm run dev                 # tsx server.ts -> Express API + Vite SPA middleware on port 3000
npm start                   # node server.ts -> same server, Node type-stripping (prod path)
```

| Command | Expected behaviour | Expected duration / output |
|---|---|---|
| `npm install` / `bun install` | Restore `node_modules` from lockfile. Bun writes `bun.lock`; npm writes `package-lock.json`. | ~10-60s cold; seconds if warm. |
| `npm run dev` | `tsx server.ts`; prints `WeightLab server running on http://0.0.0.0:3000`. Vite middleware mode (HMR). | Ready in ~1-3s. |
| `npm start` | `node server.ts`; if `NODE_ENV=production`, serves `dist/` statically; else Vite middleware. | Ready ~1s. Requires prior `npm run build` for prod. |
| `npm run preview` | `vite preview` static preview of `dist/`. | Only after build. |

Dev-server endpoints are listed in §8.1. Restart procedure: §8.3.

### 2.2 Lint / typecheck (the `tsc` you can trust)

```powershell
npm run lint        # tsc --noEmit — the daily gate. Clean at Phase 1 end.
```

Equivalent explicit form (immune to Quirk 1):

```powershell
node node_modules/typescript/bin/tsc --noEmit
```

Expected: silent exit 0 when clean (no output is success). Any diagnostics
print as `file(line,col): error TSxxxx: ...`.

### 2.3 Tests (full offline suite)

```powershell
npx tsx --test src/core/*.test.ts
```

| Fact (Phase 1 end, `CONTEXT.md` §2/§18) | Value |
|---|---|
| Tests passing | **149 / 149** (92 original + 21 Phase 0 + 36 Phase 1) |
| Duration | **~15-17 s** (transplant / column-read paths dominate) |
| Test files | `src/core/*.test.ts` incl. `phase0-*.test.ts`, `phase1-*.test.ts` |
| Network | None — fully offline (synthetic fixtures + in-memory codecs) |

Single-file run (e.g. regression hunt):

```powershell
npx tsx --test src/core/phase0-quant.test.ts
npx tsx --test src/core/codecs.test.ts
```

> `npx tsx` works even though `npx tsc` does not — `tsx` resolves via its
> package bin, not the broken `.bin/tsc` shim. If `npx tsx` ever fails the
> same way, fall back to `node node_modules/tsx/dist/cli.mjs --test ...`
> pattern or `bunx tsx --test ...`. Verify before inventing flags.

### 2.4 Build

```powershell
npm run build       # vite build -> dist/
```

Expected (verified `dist/` contents): single JS chunk
`dist/assets/index-BftF5RRr.js` = **1,922,811 bytes (~1.92 MB)**, gzip ~534 kB,
plus `index-*.css` (~50,823 B). Build time ~0.4-2 s on this machine
(`CONTEXT.md` §17: "~0.4s"). Single-chunk is a known Phase 5 item
(code-splitting via Vite 8 `build.rolldownOptions.output.codeSplitting` +
`React.lazy`) — not a regression when you see one chunk.

### 2.5 Strict check + coverage (phase gates)

```powershell
# Strict gate (repo tsconfig does NOT enable strict — this is the real bar):
node node_modules/typescript/bin/tsc --noEmit --strict
# Expected: clean (verified passing at Phase 1 end). Exit 0, no output.

# Core coverage (Node experimental test coverage):
npx tsx --experimental-test-coverage --test src/core/*.test.ts
```

Last measured coverage (recorded in `CONTEXT.md` §2, core = `src/core`):

| Metric | Value |
|---|---|
| Lines | **88.2%** |
| Branches | **73.9%** |

Phase 5 gate target (§13 of CONTEXT): coverage ≥88% core lines, maintained
per phase. If a change drops core lines below 88%, add tests in the same phase.

### 2.6 The standard verification gate (run after every phase)

```powershell
node node_modules/typescript/bin/tsc --noEmit --strict   # 1. strict types
npx tsx --test src/core/*.test.ts                        # 2. 149 tests (growing per phase)
npm run build                                            # 3. production bundle
# then refresh both graphs (§3.3, §4.4) and update CONTEXT.md counts
```

Phase 1 end state on all four: tsc clean, strict clean, 149/149, build passes.

---

## 3. Graphify operations — knowledge graph (code + docs)

Graphify turns the repo into a queryable graph (`graphify-out/graph.json`) with
god nodes, community structure, and cross-file relationships. `AGENTS.md`
lines 1-13 mandate graph-first: **use the graph before your first grep/search/
read for any codebase question**, and put that rule in every subagent prompt.

### 3.1 Install — the double-y trap

```powershell
uv tool install graphifyy
```

- PyPI package name is **`graphifyy` (double-y)**. The installed CLI command is
  **`graphify` (single-y)**. There is **no `graphify` package on PyPI** —
  `pip install graphify` / `uv tool install graphify` will fail or fetch an
  unrelated stub. This is the single most common Graphify install mistake.
- Verified installed version: `graphify 0.9.129` (`graphify --version`).
- Binary location: `%USERPROFILE%\.local\bin\graphify.exe`
  (+ `graphify-mcp.exe` alongside it). uv tool env:
  `%APPDATA%\uv\tools\graphifyy\`, whose Python is recorded verbatim in
  `graphify-out/.graphify_python`
  (`C:\Users\rajwa\AppData\Roaming\uv\tools\graphifyy\Scripts\python.exe`).
- Upgrade: `uv tool install --force graphifyy` (uv idiom) or
  `uv tool upgrade graphifyy`. Re-register the project skill after upgrade (§3.2).

### 3.2 Project registration (3000-ft view)

Three artifacts were wired into this repo at install time (all verified present):

| Artifact | Path | Role |
|---|---|---|
| Project skill | `.opencode/skills/graphify/SKILL.md` (+ `references/{add-watch,exports,extraction-spec,github-and-merge,hooks,query,transcribe,update}.md`, `.graphify_version`) | Full `/graphify` pipeline instructions the agent follows when the user types `/graphify`. |
| Agent rules | `AGENTS.md` §"graphify" (lines 1-13) | The graph-first rules summarised in §3.5. Always obey; never delete. |
| OpenCode plugin hook | `.opencode/plugins/graphify.js` | Prepends `[graphify] knowledge graph at graphify-out/. For focused questions, run graphify query ...` to the first shell command of a session (once per session, via `globalThis.__graphifyReminded`). Uses `;` not `&&` (PowerShell 5.1, Quirk 4). |

Registration command (verified in `graphify --help` / `graphify install --help`):

```powershell
& "$env:USERPROFILE\.local\bin\graphify.exe" opencode install
# equivalent generic form:
& "$env:USERPROFILE\.local\bin\graphify.exe" install --platform opencode
# verified help: "opencode install  write graphify section to AGENTS.md + tool.execute.before plugin (OpenCode)"
# flags: [--project] [--strict] [--platform P|P]; --strict blocks first raw Read/Grep per session (Claude Code hooks only)
```

Undo: `graphify opencode uninstall` (removes AGENTS.md section + plugin;
skill dir cleanup is manual if needed). `graphify uninstall --purge` also
deletes `graphify-out/` — **never run `--purge` on this repo casually**.

### 3.3 Refreshing the graph

After modifying code (mandatory per `AGENTS.md`):

```powershell
& "$env:USERPROFILE\.local\bin\graphify.exe" update .
```

- `update <path>` = "re-extract code files and update the graph (no LLM needed)"
  (verified in top-level `--help`). AST-only, fast, no API cost.
- `--force` (or env `GRAPHIFY_FORCE=1`): overwrite `graph.json` even if the
  rebuild has fewer nodes — use after refactors that *delete* code, otherwise
  the updater refuses a shrinking graph.
- `--no-cluster`: skip clustering, write raw extraction only.
- A full semantic rebuild (docs/papers/images + community naming) is the
  `/graphify` skill pipeline (§3.4), not `update`. Reserve it for major
  doc reshuffles; it costs LLM tokens/time.
- Dirty `graphify-out/` files after hooks/updates are **expected** — never a
  reason to skip graphify. A committed `graph.json` is rewritten whole each
  build, so a huge diff is normal, not churn (repo is not git yet — §3.7).

Related verified subcommands (from `graphify --help`):

```powershell
graphify watch <path>          # watch a folder, rebuild on code changes
graphify cluster-only <path>   # rerun clustering on existing graph (--no-viz, --no-label, --backend, --model, ...)
graphify label <path>          # (re)name communities with LLM backend (see caveat §3.6)
graphify check-update <path>   # cron-safe needs_update check
graphify hook install|uninstall|status   # git post-commit/post-checkout/... hooks (inactive: no git repo)
graphify merge-driver <base> <current> <other>  # git merge driver for graph.json unions
```

### 3.4 The full `/graphify` skill pipeline (what the skill does)

When the user types `/graphify` (per `.opencode/skills/graphify/SKILL.md`,
verified head), `AGENTS.md` says: **use the installed skill before anything
else.** The pipeline, in order:

1. **Detect** — inventory files in the target path (code/docs/papers/images).
2. **Extract** — AST extraction for code (free/local) + semantic LLM extraction
   for docs/papers/images (costs tokens; `--mode deep` = aggressive INFERRED
   edges; backend auto-detected from API keys, override with `--backend`).
3. **Build** — assemble `graphify-out/graph.json` (nodes/edges with
   EXTRACTED/INFERRED/AMBIGUOUS confidence + provenance), run community
   detection (Leiden; thin communities may be omitted from the report list).
4. **Label** — name communities (`graphify label`, §3.6).
5. **Emit** — `GRAPH_REPORT.md` (plain-language report), `graph.html`
   (interactive viz, default; `--no-viz` to skip, `--no-html` variants per
   skill), plus optional exports: `--wiki` (agent-crawlable wiki under
   `graphify-out/wiki/`), `--obsidian`, `--svg`, `--graphml`, `--neo4j[ -push]`,
   `--falkordb[ -push]`, `export callflow-html`, `export tree`.

Verified skill usage surface: bare `/graphify [path]`, `/graphify <github-url>`
(clone-then-build), `--update` (incremental), `--force` (full rebuild allowing
shrink), `--cluster-only`, `--watch`, `graphify add <url>` (fetch to `./raw`
then update), `graphify query|path|explain` (fast path, next subsection).

**Fast path (existing graph):** if `graphify-out/graph.json` exists and the
request is a codebase question (not an explicit rebuild), skip detect/extract
entirely and answer from terse lookups (§3.5). This is the daily-workflow —
99% of Graphify use on this repo is reads, not rebuilds.

Current `graphify-out/` contents (verified): `graph.json` (1,586,568 B),
`graph.html` (1,566,856 B), `GRAPH_REPORT.md` (28,753 B), `manifest.json`,
`.graphify_labels.json` (+ `.sig`, `.pending.json`), `.graphify_python`,
`.graphify_root`, `.graphify_partition_cache.json`, `.graphify_build*.json`,
`cost.json`, `cache/`, `2026-12-09/`. No `wiki/` dir at verification time
(`AGENTS.md`: use `wiki/index.md` *if it exists*).

### 3.5 Query commands — with this repo's real output shapes

Canonical prefix: `& "$env:USERPROFILE\.local\bin\graphify.exe" ...`
(abbreviated `graphify ...` below). All take `--graph <path>`
(default `graphify-out/graph.json`). Exit codes for `query|path|explain`:
`0` answer, `3` ambiguous name (candidates listed), `4` no node matches.

**Terse structural lookups (prefer these; far cheaper than `query`):**

| Command | Verified behaviour on this repo |
|---|---|
| `def NAME` | `src/core/quantCodecs.ts:789  export function quantizeBlock(values: Float32Array, dtype: string): Uint8Array {` — one `file:line  source-line` per definition; lists all if ambiguous. Accepts `Class.method` / `FILE:NAME`. |
| `callers NAME [--depth N]` | Graph call sites, then an **rg cross-check**: e.g. `quantizeBlock` graph hits (`demoModels.ts:405 makeBank()`, `quantCodecs.ts:1911 encodeFloat32ToTensorBytes()`, ...) followed by `rg found 28 call line(s) the graph has no edge for (graph-miss):` with test-file lines. **Do not re-grep to confirm** — the cross-check already ran. `--depth 3` = callers-of-callers. |
| `callees NAME` | Outgoing call sites: `dequantizeBlock` -> `f16ToF32()` L421, `getScaleMinK4()` L511, `e8m0ToF32()` L666, `ue4m3ToF32()` L679 (all `quantCodecs.ts`). |
| `chain FROM TO` | One hop per line `file:line  caller() -> callee()  <source line>`. Verified: `chain encodeFloat32ToTensorBytes quantizeBlock` -> `quantCodecs.ts:1911 encodeFloat32ToTensorBytes() -> quantizeBlock()  const encoded = quantizeBlock(chunk, upper);`. **No path is a valid answer**: `chain quantizeBlock dequantizeBlock` -> `no call path from 'quantizeBlock' to 'dequantizeBlock'` (they are siblings, not caller/callee). |
| `importers FILE_OR_MODULE` | Files importing it: `importers src/core/quantCodecs.ts` -> `RightInspector.tsx:12`, `Scene3DTensorEditor.tsx:23`, `binary3DLayout.ts:2`, `codecs.test.ts:24`, `demoModels.ts:4`, ... |
| `tests NAME` | Test files exercising NAME: `tests quantizeBlock` -> `src/core/phase0-quant.test.ts:116  compareSets()` (graph edges only; `callers` rg-check is broader). |
| `outline FILE` | Symbol table with lines: `outline src/core/quantCodecs.ts` -> `L11 _f32Buf`, `L25 f16ToF32()`, `L40 f32ToF16()`, ... Use before reading a big file. |

**Broad / relational queries:**

| Command | Verified behaviour on this repo |
|---|---|
| `query "<question>" [--dfs] [--budget N] [--depth N] [--seed X] [--context C]` | BFS (default depth 2, budget 2000 tokens) over `graph.json`. Verified: `query "how does quantizeBlock work"` -> header `Graph: graphify-out/graph.json (1452 nodes) \| Traversal: BFS depth=2 \| Start: ['quantizeBlock()'] \| 87 nodes found`, then `[!] TRUNCATED: showing 60 of 87 nodes (~2000-token budget)... raise the token budget to 2876`, then `NODE quantizeBlock() [src=src/core/quantCodecs.ts loc=L789 community=Quantization Codecs Core]` lines. Raise `--budget` or lower `--depth` when truncated; answer may be in cut nodes. |
| `path "A" "B" [--directed\|--undirected]` | Shortest path with edge provenance. Verified: `path quantizeBlock dequantizeBlock` -> `Shortest path (2 hops): quantizeBlock() <--contains [EXTRACTED]-- quantCodecs.ts --contains [EXTRACTED]--> dequantizeBlock()` + `Path confidence: EXTRACTED (weakest hop 1: contains)`. |
| `explain "X" [--all]` | Node card + neighbours (default top-20 most connected). Verified: `explain quantizeBlock` -> `ID: src_core_quantcodecs_quantizeblock`, `Source: src/core/quantCodecs.ts L789`, `Community: Quantization Codecs Core`, `Degree: 19`, then `<--/-->` connection list with relation, confidence, `file:line`. |
| `section "X" [--max-chars N]` | Prints a Markdown section (heading + subsections) by heading text; `docs/api.md#X` disambiguates files. **Caveat (verified):** `section "Run / verify commands"` and `section "CONTEXT.md#Run / verify commands"` both returned `No node matching ... found` on this repo — section lookup needs a *graph node* for the heading; if it misses, just read the file. Exit 1 on miss is expected, not a crash. |
| `affected "X" [--relation R] [--depth N]` | Reverse traversal (impacted nodes). Verified: `affected quantizeBlock` -> relation list (`calls, indirect_call, references, imports, ...`), `Depth: 2`, then `- makeBank() [calls] src/core/demoModels.ts:L405` etc. |
| `god-nodes [--top N] [--json]` | Most-connected hubs. Verified `--top 5`: `1. useWeightLabStore() - 88 edges`, `2. TensorRecord - 47`, `3. getDtypeSpecForName() - 47`, `4. decodeTensorBytesToFloat32() - 47`, `5. UnifiedModel - 43`. |
| `cycles [--max-length N] [--top N] [--json]` | Circular import detection at file level (default max length 5, top 20). |
| `benchmark [graph.json]` | Token-reduction vs naive full-corpus approach. |
| `diagnose multigraph [--json]` | Same-endpoint edge-collapse risk report. |
| `save-result` / `reflect` | Q&A memory loop: persist query/path/explain results (`--outcome useful\|dead_end\|corrected`) and aggregate into `graphify-out/reflections/LESSONS.md`. |

Reading discipline (from `AGENTS.md`, verbatim intent): graph first, then read
**only the lines the commands point to**. `GRAPH_REPORT.md` only for broad
architecture review. Dirty graph files never justify skipping the graph.

### 3.6 Graph stats history + label caveat

| Snapshot | Nodes | Edges | Communities | Note |
|---|---|---|---|---|
| Code-only AST build | 1,151 | — | — | First graph: code files only, no doc semantics. |
| + docs/semantic pass | 1,336 | — | — | Docs/papers/images merged (the `/graphify` full pipeline). |
| After Phase 1 (`graphify update .`) | **1,452** | **3,888** | **119** (67 shown, 52 thin omitted in report) | Verified live: `GRAPH_REPORT.md` header + `query` header `(1452 nodes)`. Extraction: 98% EXTRACTED / 2% INFERRED (90 edges, avg conf 0.84) / 0% AMBIGUOUS. Corpus: 84 files ≈ 281,920 words. |

Community labels are LLM-generated (`graphify label <path>`, verified flags:
`--missing-only`, `--backend`, `--model`, `--max-concurrency` default 4,
`--batch-size` default 100). **Caveat:** after `update` adds/removes code,
new or shifted communities can appear as `Community N` placeholders or carry
stale names until labels are refreshed. `graphify update .` deliberately does
**not** re-run LLM labeling (AST-only, zero API cost) — so a placeholder label
after an update is normal, not corruption. Refresh only when labels actually
matter for navigation: `graphify label .` (or `--missing-only` to name just
the placeholders, cheaper). `cluster-only --no-label` likewise keeps
placeholders on purpose.

### 3.7 `.graphifyignore` suggestion (future git hygiene)

This repo is **not git** today (verified), so nothing below is enforced yet.
If/when `git init` happens, a committed `graphify-out/graph.json` will be
rewritten whole on every build — huge diffs are expected (`AGENTS.md` says do
not flag as churn) — but the *derived/visual/cache* bulk should be ignored.
Suggested `.graphifyignore` (graphify's own ignore file; takes priority over
`.gitignore` unless `--no-gitignore` on `extract`) and `.gitignore` graph lines:

```gitignore
# .graphifyignore — keep graphify from re-ingesting its own output
graphify-out/
dist/
node_modules/
```

```gitignore
# .gitignore additions (decide deliberately at git-init time)
graphify-out/graph.html
graphify-out/cache/
graphify-out/.graphify_partition_cache.json
graphify-out/.graphify_labels.json.sig
# keep: graphify-out/graph.json + GRAPH_REPORT.md (shared navigation), or ignore all if team prefers rebuild-on-clone
```

Until git exists, `.graphifyignore` alone is still useful: it stops a future
`graphify` full rebuild from treating `graphify-out/` itself as corpus.

---

## 4. GitNexus operations — call graph, impact analysis, MCP

GitNexus (`AGENTS.md` lines 15-58) is the second graph: symbol-level call
graph + execution flows for blast-radius analysis. Its rules are stricter
than Graphify's: **impact before edit, detect-changes before commit, HIGH/
CRITICAL must be warned, UNKNOWN is never "safe"** (§4.6).

### 4.1 Install

```powershell
npm install -g gitnexus        # verified installed: 1.6.12
$env:GITNEXUS_SKIP_OPTIONAL_GRAMMARS = "1"   # set BEFORE install to skip optional tree-sitter grammars
npm install -g gitnexus
```

- Global shim: `%APPDATA%\npm\gitnexus.ps1` / `gitnexus.cmd` (PowerShell
  resolves `.ps1` first — source of Quirk 2 noise).
- Upgrade later: `gitnexus update` (verified help: installs latest published
  `npm i -g gitnexus@<x.y.z>`), or repeat `npm i -g gitnexus`.
- Remove everything: `gitnexus uninstall` (verified: dry-run preview by
  default, `-f/--force` to apply; reverses `setup` MCP entries/skills/hooks).

### 4.2 OpenCode registration (`setup -c opencode`)

```powershell
gitnexus setup -c opencode
```

Verified `gitnexus setup --help`: `-c, --coding-agent <agents>` — "Configure
only these coding agents (comma-separated or repeatable)". What it wrote here:

| Artifact | Location | Verified shape |
|---|---|---|
| MCP server entry | `%USERPROFILE%\.config\opencode\opencode.json` -> `mcp.gitnexus` | `{"type":"local","command":["C:\\Users\\rajwa\\AppData\\Roaming\\npm\\gitnexus.cmd","mcp"]}` (read live from config; no secrets involved). |
| Project skills (12 installed globally/by setup; 6 project copies) | `%USERPROFILE%\.config\opencode\skills\` + `<repo>\.claude\skills\gitnexus-*` | Project copies verified: `gitnexus-cli`, `gitnexus-debugging`, `gitnexus-exploring`, `gitnexus-guide`, `gitnexus-impact-analysis`, `gitnexus-refactoring` — the exact six `AGENTS.md` §CLI table points at (`.claude/skills/gitnexus-*/SKILL.md`). |
| Plugin/hooks | per-editor setup output | `gitnexus uninstall` reverses all of it. |

**Restart OpenCode after `setup`** (or after any `opencode.json` MCP edit):
MCP servers are loaded at session start; a running session will not pick up the new server until restart. Editors differ; when in doubt, restart and re-check with `list_repos` / `gitnexus list`.
### 4.3 Indexing this repo (`analyze --skip-git`)

This folder is **not a git repository**, so plain `gitnexus analyze` fails
git-root discovery. Always:

```powershell
gitnexus analyze --skip-git
# verified flag: "--skip-git  Treat the provided path/cwd as the index root
# and skip parent git-root discovery" (analyze --help)
```

Fallback runner (in-repo, verified `.gitnexus/run.cjs`, 19,564 B):

```powershell
node .gitnexus/run.cjs analyze --index-only --skip-git
node .gitnexus/run.cjs impact "quantizeBlock" --direction upstream --repo .
node .gitnexus/run.cjs detect-changes --scope all --repo .
```

Bootstrap with no `run.cjs`: `bunx gitnexus@latest analyze` (or `pnpm dlx`;
avoid npm 11 `npx` — known crash, AGENTS.md issue #1939). Add `--skip-git` here
regardless of runner. Useful verified flags: `--index-only` (skip AGENTS.md/
skills injection), `--repair-fts` (§4.5), `-f/--force`, `--pdg` (opt-in CFG/PDG
substrate, needed only for `explain` taint — not built for this index),
`--skills`/`--skip-skills`/`--skip-agents-md`, `--name <alias>`, `-v/--verbose`.

### 4.4 CLI command reference (all `--help`-verified, 1.6.12)

| Command | Verified signature | Notes for this repo |
|---|---|---|
| `gitnexus analyze [path]` | `--skip-git`, `--repair-fts`, `--index-only`, `-f`, `--pdg`, `--watch`, ... | The refresh command here. |
| `gitnexus status [-r repo] [--json]` | verified | Non-git folder: prints `Not a git repository.` — expected; use `list`. |
| `gitnexus list` | no options | Verified: `weightsmith (2)`, 104 files, 7452 symbols, 17150 edges, 115 clusters, 548 processes. |
| `gitnexus query [-q text] [-r repo] [-c context] [-g goal] [-l N] [--content]` | execution flows for a concept | **Degraded**: FTS unavailable, empty + warning (§4.5). |
| `gitnexus impact [target] [-d upstream] [--depth N] [--summary-only] [--include-tests] [-f file] [--kind] [-u uid]` | blast radius (depth 3, limit 100/level) | Pre-edit gate. `--summary-only` first for hubs. |
| `gitnexus context [name] [-r] [-f] [-u] [--content]` | 360° symbol view | Verified shape §4.6. |
| `gitnexus detect-changes [-s scope] [-b base-ref] [-r]` | `unstaged` (default)/`staged`/`all`/`compare` | Pre-commit gate; non-git folder => limited/no-op (§4.6). Alias `detect_changes`. |
| `gitnexus serve [-p port] [--host]` | port default `4747`, host `127.0.0.1` | Web UI; binds IPv6 `::1` here — use `localhost` (§8.2). |
| `gitnexus mcp [--http] [-p] [--host] [--auth-token]` | stdio default; HTTP = `POST /mcp` + SSE | How OpenCode launches it (`gitnexus.cmd mcp`). |
| `gitnexus clean [-f] [--all] [--branch]` | delete index for current repo | Destructive to index only; re-analyze rebuilds. |
| `gitnexus remove <target> [-f]` | by alias/name/path, no cwd needed | Idempotent on unknown targets. |
| `gitnexus index [path...] [-f] [--allow-non-git]` | register existing `.gitnexus/` | Recovery if registry entry lost. |
| `gitnexus doctor` | capabilities + embedding config | FTS/vector diagnostic (§4.5). |
| `gitnexus cypher <query> [-r] [-l N]` | raw Cypher | Read `gitnexus://repo/{name}/schema` first. |
| `gitnexus trace <from> <to>` | shortest directed call path | CLI twin of graphify `chain`. |
| `gitnexus check` | import-cycle checks | Read `enumeration` before `cycleCount`. |
| `gitnexus wiki [path]` / `group` / `embeddings` / `eval-server` / `publish` / `augment` / `auto-sync` / `watch` | niche | See `gitnexus --help`; `watch` ambiguous — use `analyze --watch`. |

Post-Phase-1 size (confirmed by `gitnexus list`): **7,452 nodes · 17,150 edges
· 115 clusters · 548 flows** (104 files).

### 4.5 Index storage, FTS failure + fix, refresh cadence

Verified `<repo>\.gitnexus\`: `lbug` 46,804,992 B (LadybugDB binary DB);
`meta.json`+`gitnexus.json` 8,733 B each (`repoPath`, `indexedAt:
2026-12-09T05:47:40.072Z`, `ftsProfile:"full"`, runner Node v26.13.0/CLI 1.6.12,
stats); `run.cjs` 19,564 B; `parse-cache/`, `parsedfile-cache/`, `graph-csv/`;
`.gitignore` (2 B). Global registry: `%USERPROFILE%\.gitnexus\registry.json`.

**FTS/BM25 broken here (structural tools fine).** Verified warning on every
query-flavoured call: `FTS extension unavailable; continuing without FTS
features. load-only policy (no install attempted); LOAD fts failed: Binder
exception: Extension: fts is an official extension and has not been installed.`
`gitnexus doctor` adds VECTOR unavailable, "exact-scan only", LadybugDB 0.18.3.
Verified consequence: `gitnexus query "expert transplant cross architecture"`
returned empty processes + FTS-degraded warning, while `impact`/`context` work.

Fix (network needed; not mid-task):

```powershell
$env:GITNEXUS_LBUG_EXTENSION_INSTALL = "auto"
gitnexus analyze --skip-git --repair-fts
# --repair-fts: "Repair/rebuild search FTS indexes without full re-analysis"
# then re-run `gitnexus doctor` + a sample query.
```

Refresh: `gitnexus analyze --skip-git` after every code-changing phase (same
moment as `graphify update .`), and before trusting impact numbers for recently
touched symbols. `indexedAt` in `meta.json` shows staleness. `--watch` +
`--debounce <ms>` exist but manual refresh was the Phase 0-1 habit.
### 4.6 Impact-before-edit rule + risk observed here

Non-negotiables (`AGENTS.md`): **impact before editing** any symbol
(`impact({target, direction:"upstream"})` MCP or `gitnexus impact <s>
--direction upstream` CLI) — never grep instead; **warn on HIGH/CRITICAL**,
never waive with `riskSharedAxes`; **UNKNOWN is unresolved, not low** —
confirm by text search; **`detect_changes({scope:"all"})` before committing**
(`partial`/`truncated:true` = unseen, not clean; re-run); **never rename by
find-replace** (MCP `rename`); graph-first (`query`/`context`/`impact`),
text search only for empty/UNKNOWN/literals; `explain` = taint (needs `--pdg`).

Live-verified 2026-12-09: `quantizeBlock` (`quantCodecs.ts:789`) ->
`risk:"CRITICAL"`, `impactedCount:35`, `direct:4, processes_affected:36,
modules_affected:8`, depths `{1:4,2:16,3:15}` (Phase-1 notes recorded 38
processes; counts drift as index refreshes — CRITICAL is stable). Direct:
`encodeFloat32ToTensorBytes`, `quantizeBlockWithCertificateAt`,
`patchQuantBlockSingleCellFloat`, `makeBank`. `transplantCrossArchExpert` ->
`HIGH`, impacted 4, direct 2, processes 4 (incl. `mixCrossArchExpert`,
`useWeightLabStore`). `pasteMoeClipboard` -> `UNKNOWN`, 0 callers, riskNote:
property-access dispatch not edged — text-search first, always. Scale:
LOW/MEDIUM/HIGH/CRITICAL/UNKNOWN; d1 WILL BREAK, d2 LIKELY, d3 MAY NEED TESTS.
`context quantizeBlock` shape: `{status:"found", symbol:{uid:"Function:src/core/
quantCodecs.ts:quantizeBlock", startLine:789, endLine:1299}, epistemic, incoming}`.

### 4.7 MCP access (Code Mode) + resources; 4.8 Web UI

Code-Mode: `tools["gitnexus"]` inside `execute`, discovered via catalog
`search(...)` (17 tools: `list_repos/query/context/impact/detect_changes/
rename/cypher` + verified `trace/explain/check` + helpers). Copy exact
signatures from search results — e.g. `tools.gitnexus.impact({target:
"quantizeBlock", direction:"upstream", summaryOnly:true})`,
`tools.gitnexus.cypher({statement:"MATCH ... RETURN ..."})`,
`tools.gitnexus.rename({symbol_name, new_name, dry_run:true})` (preview default).
Resources: `gitnexus://repo/weightsmith (2)/context|clusters|processes|
process/{name}` + `.../schema` (read before raw cypher). CLI twins (§4.4,
`node .gitnexus/run.cjs ...`) cover MCP-down cases.

Web UI: `gitnexus serve --port 4747` -> `http://localhost:4747` (NOT
`127.0.0.1` — IPv6 `::1`, §8.2). Stop Ctrl+C; re-`analyze` after code changes.

---

## 5. Subagent swarm playbook (Phases 0-1 pattern)

1. **Disjoint file lanes**: one owner per production file (+ its test file);
   lead alone integrates store/UI wiring. No concurrent edits to same file.
2. **Test naming**: `src/core/phaseN-<area>.test.ts` (e.g. `phase0-quant.test.ts`,
   `phase1-certificates.test.ts`); regression test names state the bug.
3. **Graph-first in every prompt**: AGENTS.md graphify rule verbatim (full-path
   exe, `def/callers/callees/chain/importers/tests/outline/query/path/explain`),
   GitNexus impact-before-edit + risk handling, "existing tests must pass",
   exact phase gate (§2.6). Prompts are big/self-contained (fresh context).
4. **Lead integration**: full gate, cross-lane wiring, both graph refreshes
   (`graphify update .`, `gitnexus analyze --skip-git`), `CONTEXT.md` counts.
   Agents never self-certify.

Failure mode: `Upstream request failed` (endpoint outage) — retry in-session
1-2x; if repeated, lead implements lane directly. Model notes: hub lanes
(`quantizeBlock` CRITICAL, `useWeightLabStore` god hook, `moeEngine`) deserve
strongest model + smallest lane; well-specified pure-function lanes tolerate
cheaper models; lead `muse-ember-1.1-free` 2M context (§7) holds both graphs +
4 transcripts. Subagent output untrusted until lead gate passes (Phase 0/1
catches: zero-scale byte, HOPE overlay cap — keep adversarial review).

---

## 6. Browser research playbook (four chatbot verifications, Dec 2026)

**Tool discipline (`browse` MCP, real user browser):** `navigate{url}` (no tab)
opens background tab -> pass returned `tab` everywhere; **snapshot before
acting**, act on refs (`e12`) via click/fill/type/select/hover/drag, re-snapshot
after every change (refs expire); verify with snapshot/screenshot/eval (a
returned click is not proof); most-specific tool (`navigate/press/scroll/
wait_for`, `eval` last resort); only use tabs you opened/were lent, close yours
at end; **logins/2FA/payments = `handoff{tab,what}` + wait** (captcha: try once,
hand off; never loop on blocked sites); no browser -> `status` explains, tell user.

**The four conversations** (user's Chrome history; **0 claims WRONG**):
DeepSeek *"MoE bug claims verification"* (exact title recorded) — bug claims
9 CORRECT/1 PARTLY (Claim-4 arithmetic wrong: offset 96B in [8,16] F32 =
row1·col8, not row3). Qwen (Qwen4-Max equivalent) — roadmap 7C/6P (HOPE does
not subsume REAP: `F_kk=E[a²]` vs `(E[a])²`; ACTMat; RegMean). ChatGPT
equivalent — 5C/8P (error decomposition -> certificates; structural analyzer;
evidence labels; initially missed MoNe/MESA). Gemini equivalent — 4C/9P (FWHT
QuaRot/QuIP#; BYOT telemetry; NVFP4 global-scale note). Converged order:
patch+fingerprint -> certificates -> AIMER/HOPE-solver -> Re-Basin/Hungarian ->
covariance probes last (synthetic-labelled).

**Honesty rule:** chatbots verify claims about *stated behaviour* against
web/literature; they cannot verify code (they never read `quantizeBlock`).
Code reads/graph edges/tests are ground truth; chatbot agreement =
"externally corroborated", never "proven here"; disagreements are leads to
reproduce by hand; record tallies CORRECT/PARTLY/WRONG in `CONTEXT.md` §12.

---
## 7. OpenCode configuration (global; names only, NO api keys)
Live-read `%USERPROFILE%\.config\opencode\opencode.json`: default `model=opencode/deepseek-v4.1-flash-free`; `compaction.auto=true`; `providers.opencode.models."muse-ember-1.1-free".limit.context=2000000` (added Phase 1, restart required, backend-limit caveat §9); provider keys (names only): `kaggle-llama, gwarden, opencode, tokenjuice, routixai, zro`; MCP keys: `servers, gitnexus` (value §4.2). `CONTEXT.md` §15 also names older tokenharbor/9router/freebuff-era presets — live keys above supersede. Never clobber: surgical one-key edits, timestamped `.bak` first (dir full of `opencode.json.bak-*`), restart after. Project surface: `.opencode/skills/graphify/`, `.opencode/plugins/graphify.js`, `.claude/skills/gitnexus-*/`.

## 8. Server operations
**WeightLab :3000** (`server.ts`): `npm run dev` (tsx+Vite middleware) / build+`npm start` (prod static `dist/`; `NODE_ENV=production`); `PORT` env override; binds `0.0.0.0`. Endpoints: `GET /api/health->{ok:true}`, `/api/hf/model-status?repo=&retry=1` (poll <10ms), `/api/hf/model?repo=` (manifest, max-age300), `/api/hf/tensor-slice?repo=&tensor=&start=&end=` (Range slice, `X-Tensor-*` headers, max-age3600), unknown `/api/*` JSON404, `/` SPA. `HF_TOKEN` in repo `.env` (`.env.example`), server-side only via `dotenv`+`hfProxyCore`; restart after change; never `VITE_`-expose.
**GitNexus UI :4747**: `gitnexus serve --port 4747` -> `http://localhost:4747` (IPv6 `::1` — `127.0.0.1` fails). Restart either: stop (Ctrl+C) -> edit/re-analyze if needed -> start -> health-check (`/api/health`, UI load, MCP `list_repos` after OpenCode restart).

## 9. Troubleshooting (symptom -> cause -> fix)
| `npx tsc` "not the tsc you are looking for" | bun `.bin` has `tsc.exe/.bunx`, no `.cmd` (§1.3) | `npm run lint` or `node node_modules/typescript/bin/tsc --noEmit --strict` |
| `graphify` not found; install fails `graphify` | PATH lacks `~/.local/bin`; PyPI pkg is `graphifyy` | Full-path exe; `uv tool install graphifyy` (§3.1) |
| `NativeCommandError` block over gitnexus output | PS wraps shim stderr (Quirk 2) | Ignore if payload follows; filter `2>&1` or use `.cmd` |
| `gitnexus status/analyze` "Not a git repository" | Folder is not git (§4.3) | `gitnexus list`; always `analyze --skip-git` |
| FTS 404/empty `query` ("install fts") | LadybugDB fts+vector never downloaded, load-only (§4.5) | Use impact/context; fix: `GITNEXUS_LBUG_EXTENSION_INSTALL=auto` + `analyze --skip-git --repair-fts`, check `doctor` |
| MCP/graph tools missing in session | Config/MCP read at start (§4.2/§7) | Restart OpenCode; verify `gitnexus list` + `list_repos` |
| `muse-ember` errors at huge context | Declared 2M > backend limit (§7) | Lower `limit.context` (bak first), restart; `compaction.auto=true` |
| Tests hang >~17s | Transplant paths regressed (§2.3) | Bisect single files; impact touched symbols; don't mask with timeouts |
| `section` no-match (exit1); `chain` no-path | No graph node / no directed call path (§3.5) | Read .md directly; try `path`/`explain` — negatives are answers |
| impact `UNKNOWN` 0 callers (store props) | Property dispatch not edged (§4.6) | Text-search + read object; treat unsafe until proven |
| `127.0.0.1:4747` refused, `localhost` works | IPv6 `::1` bind (§8.2) | Always `localhost` URLs |
| Port 3000 in use | Stale dev server | Ctrl+C old terminal or `$env:PORT=3001`; check `/api/health` |
| bun vs npm lockfile/shim churn | Mixed installers (Quirk 6) | One installer/phase; bun=>§2.2 tsc workaround, npm=>`.cmd`+Phase5 `npm ci` needs `package-lock.json` |
| `Community N` labels after update | AST-only update, no LLM label (§3.6) | `graphify label . --missing-only` |
| Subagent `Upstream request failed` | Endpoint outage (§5) | Retry in-session 1-2x, lead takes lane |
| Browser stuck login/2FA | Real-browser auth (§6.1) | `handoff` tab, wait; never loop |
| Grepped before graphs | AGENTS rule skipped | Stop, `def/callers/query/...` first; mandate in subagent prompts |

## 10. Appendix — verified by `--help` / live probes (2026-12-09)
Graphify: `--help` (all subcommands incl. update/label/query flags, exit 0/3/4), `--version` (0.9.129), `install --help`, `update/label/opencode install --help` (fallback to top-level), live `def callers callees chain importers tests outline query path explain section affected god-nodes` (outputs §3.5). GitNexus: `--help,--version` (1.6.12), `analyze serve setup query impact context detect-changes clean status list mcp doctor cypher trace remove wiki index uninstall update --help`, live `list` (7452/17150/115/548), `status` (not-a-git), `impact` quantizeBlock CRITICAL/transplant HIGH/paste UNKNOWN, `context`, `query` (FTS-empty), `doctor` (FTS+VECTOR down), `node .gitnexus/run.cjs --help`. Env: versions+`Get-Command` (§1.1), dir listings, live `opencode.json` keys (no secrets), `package.json`/`server.ts` reads, `npx tsc` stub repro, `dist` sizes, `bun.lock`, `.env.example`. *End Section D — keep gate green (§2.6), refresh both graphs, update CONTEXT.md counts per phase.*
