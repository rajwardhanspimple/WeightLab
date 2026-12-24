---
name: opencode-warp
description: >-
  Deploy OpenCode sessions and headless OpenCode subagent workers through OpenCode Warp's
  rotating Cloudflare WARP IP relay (`ocwarp.exe`). Use whenever the user asks to run
  OpenCode, deploy subagents via OpenCode, run coding tasks through WARP / rotating IPv6 IPs,
  rotate or check the WARP exit IP, or manage OpenCode Warp sessions and settings.
---

Location of this software is at D:\OpenCodeWarp

# OpenCode Warp Agent & Session Deployment

Use `ocwarp` so every OpenCode session routes AI model traffic through OpenCode Warp's rotating WARP exit IP while keeping search (`mcp.exa.ai`, etc.) and ordinary web fetches direct. **Never** run bare `opencode` directly when OpenCode Warp routing is wanted — bare `opencode` lacks the relay proxy environment.

## Locating `ocwarp`

Use `ocwarp` if it is on `PATH`; otherwise invoke `D:\OpenCodeWarp\dist\ocwarp.exe` (or run `ocwarp setup` once to register `PATH` and the global skill).

## Quick Workflow for Deploying Subagent Tasks

1. **Check or start the shared host** (optional — `ocwarp agent` also does this safely via a cross-process startup mutex):
   ```powershell
   ocwarp daemon start
   ocwarp status --json
   ```
   If the OpenCode Warp GUI (`OpenCodeWarp.exe`) is already running in the tray, `ocwarp` automatically shares it over authenticated loopback IPC without restarting it.

2. **Deploy a headless OpenCode task (recommended for AI agents & subagents)**:
   ```powershell
   ocwarp agent --folder "D:\path\to\repo" --prompt "Investigate and fix ..." --json
   ```
   Key flags:
   - `--folder DIR` (`-f`): Working directory for the OpenCode session (defaults to CWD for `agent`).
   - `--prompt "..."` (`-p`): Task prompt for `opencode run --auto`.
   - `--model provider/model` (`-m`): Model override (e.g. `opencode/deepseek-v4.1-flash-free`).
   - `--session ses_...` (`-s`): Continue an existing OpenCode session.
   - `--fresh-ip` (`--rotate`): Rotate WARP to a fresh, usability-probed exit IP before running.
   - `--auto-retry N`: Auto-rotate WARP IP and retry on free usage limit / HTTP 429 / connection reset (default `2`).
   - `--timeout N`: Seconds before aborting a hung run (default `600`).
   - `--detach` (`-d`): Run in the background and write output to `%LOCALAPPDATA%\OpenCodeWarp\logs\session-*.log`.
   - `--json`: Return structured JSON (`success`, `exitCode`, `sessionId`, `relayUrl`, `exitIp`, `attempts`, `rotationsTriggered`, `output`, `error`).

3. **Running multiple parallel subagent sessions**:
   - Multiple `ocwarp agent` / `ocwarp deploy` / `ocwarp exec` calls can run concurrently. They serialize daemon startup on `Local\OpenCodeWarp.HostStartup` and share one live relay.
   - Monitor or stop active sessions:
     ```powershell
     ocwarp sessions --json
     ocwarp stop <pid|id|all>
     ```

4. **Interactive or arbitrary `opencode` commands**:
   - Inline TUI in current terminal: `ocwarp deploy --folder "D:\path\to\repo"`
   - Separate console window: `ocwarp deploy --new-window --folder "D:\path\to\repo"`
   - Arbitrary `opencode` CLI subcommand through the relay: `ocwarp exec --folder "D:\path\to\repo" -- <opencode args...>`

## Troubleshooting & Verification

- Verify split routing (AI -> WARP, search -> direct, web fetch -> 200): `ocwarp split-test`
- Force an IP rotation with relay verification + DeepSeek usability probe: `ocwarp rotate --force`
- Reconnect a dropped WARP tunnel: `ocwarp reconnect`
- Inspect or update settings (e.g. `scope`, `auto-rotate-minutes`, `rotate-on-rate-limit`): `ocwarp config show` / `ocwarp config set <key> <value>`
- Check recent logs: `ocwarp logs --tail 80`
