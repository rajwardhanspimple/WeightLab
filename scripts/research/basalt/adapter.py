"""Read-only WeightLab adapter for the pinned single-slot Basalt capture format."""

from __future__ import annotations

import collections
import gzip
import json
import math
import re
from pathlib import Path

from gate import PROTOCOL, Blocked, E, M, S, config, digest, need, sha
from placement import check_scores, pair

SCHEMA = "weightlab.basalt.capture.v1"
ARMS = ("baseline", "identity_replay", "reroute_control", "expert_placement")
BENCH = ("vanilla", "patched_off", "traced", "tiered")
TELEMETRY = (
    "ttft_ms",
    "prefill_tok_s",
    "decode_tok_s",
    "peak_vram_bytes",
    "peak_host_rss_bytes",
    "cache_hit_rate",
    "ram_experts_bytes",
    "vram_experts_bytes",
    "hits",
    "file_reads",
    "lookups",
    "offloaded",
    "pcie_count",
    "pcie_bytes",
    "pcie_ms",
)
NO_TRACE = "REPLAY_ONLY: No real Basalt capture supplied. Provide a capture directory containing manifest.json, observed.json and routes.tsv.gz. No values were generated."


def hash_ok(s):
    return isinstance(s, str) and bool(re.fullmatch(r"[0-9a-f]{64}", s))


def parse_row(line, prompt_tokens, output_tokens):
    """Raw field 0 is the engine path, not the causal phase. Last prompt row runs in verify."""
    bits = line.split()
    k = M["top_k"]
    need(
        len(bits) == 4 + 3 * k and bits[0] in ("prefill", "decode") and bits[3] in ("0", "1"),
        "unexpected Basalt route row",
    )
    try:
        pos, layer = map(int, bits[1:3])
        ids = list(map(int, bits[4::3]))
        weights = list(map(float, bits[5::3]))
        resident = list(map(int, bits[6::3]))
    except ValueError as e:
        raise Blocked("invalid route numeric field") from e
    need(
        0 <= layer < M["layers"] and 0 <= pos < prompt_tokens + output_tokens - 1,
        "trace index out of range",
    )
    need(bits[0] == "decode" or pos < prompt_tokens - 1, "prefill kernel used outside prompt")
    need(
        len(set(ids)) == k and all(0 <= i < M["experts"] for i in ids),
        "expert IDs must be unique, in range and top-k",
    )
    need(all(r in (-1, 0, 1) for r in resident), "unknown residency encoding")
    need(all(math.isfinite(v) and 0 <= v <= 1 for v in weights), "invalid routed probability")
    total = math.fsum(weights)
    renorm = bits[3] == "1"
    need(
        0 < total <= 1 + 1e-5 and (not renorm or abs(total - 1) <= 1e-5),
        "router mass inconsistent with renormalization",
    )
    return {
        "phase": "prefill" if pos < prompt_tokens else "decode",
        "token_index": pos,
        "engine_path": bits[0],
        "layer_id": layer,
        "selected_expert_ids": ids,
        "router_weights": weights,
        "renormalized": renorm,
        "shared_expert": {"count": M["shared"], "gate": None},
        "tier": ["VRAM" if r == 1 else None for r in resident],
        "static_vram_membership": [None if r < 0 else bool(r) for r in resident],
        "cache_hit": None,
        "layer_cuda_ms": None,
        "layer_wall_ms": None,
        "pcie_bytes": None,
        "pcie_ms": None,
    }


def provenance(m):
    need(
        m.get("schema") == SCHEMA and m.get("origin") == "LIVE_BASALT",
        "expected an actual Basalt capture, not a synthetic or unrelated run",
    )
    need(m.get("protocol_sha256") == digest(PROTOCOL), "wrong protocol version")
    arm = m["arm"]
    need(arm in ARMS + BENCH + ("discovery",), "unknown study arm")
    traced = arm not in ("vanilla", "patched_off", "tiered")
    need(m["engine"] == E and m["model"] == M, "wrong engine/model pins")
    need(m["patched"] == (arm != "vanilla") and m["trace_enabled"] == traced, "trace/build mismatch")
    need(
        hash_ok(m["binary_sha256"]) and hash_ok(m["inputSha256"]) and hash_ok(m["observed_sha256"]),
        "missing linked hashes",
    )
    need(
        m["hardware"]["sm"] in ("sm_120", "sm_121")
        and m["hardware"]["driver"]
        and m["hardware"]["name"],
        "invalid Blackwell evidence",
    )
    need(
        m["policy"] == ("constrained" if arm == "tiered" else "default")
        and m["config_sha256"] == digest(config(m["policy"])),
        "unexpected cache policy",
    )
    need(m["sampling"] == PROTOCOL["controls"], "decoding controls changed")
    need(
        m["gate"] == {"mode": "LIVE_BASALT", "doctor": 0, "flags": 0, "plan": 0, "config_check": 0},
        "prerequisite not verified",
    )
    need(
        m["prompt_tokens"] > 0
        and m["output_tokens"] > 0
        and m["prompt_tokens"] + m["output_tokens"] <= S["max_context"],
        "empty or excessive context",
    )
    need(m["cache_n"] == 0 and m["speculated"] is False, "unexpected cache reuse or drafting")
    need(
        len(m["token_ids"]) == m["output_tokens"]
        and all(type(t) is int and 0 <= t < M["vocab_size"] for t in m["token_ids"]),
        "token IDs missing",
    )
    need(hash_ok(m["response_logprob_sha256"]), "missing output distribution receipt")
    need(
        hash_ok(m["pack"]["sha256"])
        and m["pack"]["byte_length"] == M["bytes"]
        and len(m["pack"]["sections"]) == 20
        and m["pack"]["sections"]["experts.layout"] == M["layout_sha256"]
        and all(hash_ok(h) for h in m["pack"]["sections"].values()),
        "unverified internal sections",
    )
    for part, h in M["section_sha256"].items():
        if arm == "expert_placement" and part == "experts":
            continue
        need(m["pack"]["sections"].get(part) == h, "section provenance mismatch: " + part)
    if arm != "expert_placement":
        need(m["pack"]["sha256"] == M["sha256"], "original pack checksum mismatch")
    if arm in ARMS:
        need(
            m["output_tokens"] == 1
            and hash_ok(m["logits_sha256"])
            and m["logit_count"] == M["vocab_size"] > max(m["token_ids"]),
            "expected one full head row",
        )
        w = m["placement"]
        pair(w["layer"], w["target"], w["donor"])
        need(
            m["task"] in (S["primary"], S["retention"])
            and m["split"] == "test"
            and type(m["correct"]) is bool
            and hash_ok(m["preregistration_sha256"]),
            "missing held-out provenance",
        )
        if arm in ("identity_replay", "expert_placement"):
            a = m["derivation"]
            need(
                a["identity"] == (arm == "identity_replay")
                and a["compatibility"]["same_layer"] == w
                and a["derived"] == m["pack"]
                and a["inverse_stream_sha256"] == M["sha256"],
                "derivation/rollback mismatch",
            )
            check_scores(a["compatibility"])
            if arm == "expert_placement":
                need(
                    m["pack"]["sha256"] != M["sha256"]
                    and m["pack"]["sections"]["experts"] != M["section_sha256"]["experts"],
                    "placement arm did not change expert bytes",
                )
    else:
        need(
            m["split"] == "train" and m["task"] in (S["primary"], S["retention"]),
            "discovery/benchmark must use discovery split",
        )
    if traced:
        need(hash_ok(m["routes_sha256"]), "missing route digest")
    for key in TELEMETRY:
        value = m["telemetry"][key]
        need(
            value is None or (type(value) in (float, int) and math.isfinite(value) and value >= 0),
            f"bad {key}",
        )
    hit = m["telemetry"]["cache_hit_rate"]
    need(hit is None or hit <= 1, "invalid hit rate")


def _link_telemetry(obs, tel):
    """Do not accept an aggregate in conflict with the native observer sidecar."""
    timings = obs["timings"]
    expected = {k: obs[k] for k in ("hits", "offloaded", "lookups", "file_reads", "ttft_ms")}
    expected["prefill_tok_s"] = timings.get("prompt_per_second")
    expected["decode_tok_s"] = timings.get("predicted_per_second")
    expected["cache_hit_rate"] = (
        obs["hits"] / obs["lookups"] if obs["lookups"] and obs["hits"] is not None else None
    )
    need(all(tel[k] == v for k, v in expected.items()), "native telemetry mismatch")
    need(
        all(tel[k] is None for k in ("pcie_count", "pcie_bytes", "pcie_ms")),
        "this observer does not measure PCIe transfers",
    )


def _safe(base, name):
    file = base / name
    need(file.is_file() and not file.is_symlink(), f"missing or linked capture file: {name}")
    return file


def manifest(directory, *, require_trace=True):
    if not directory or not (Path(directory) / "manifest.json").is_file():
        raise Blocked(NO_TRACE)
    directory = Path(directory)
    try:
        path = _safe(directory, "manifest.json")
        need(path.stat().st_size < 2**20, "manifest too large")
        m = json.loads(path.read_text())
        need(isinstance(m, dict), "expected capture manifest object")
        provenance(m)
        if require_trace:
            need(m["trace_enabled"], NO_TRACE)
        obs = _safe(directory, "observed.json")
        need(sha(obs) == m["observed_sha256"], "observer digest mismatch")
        observed = json.loads(obs.read_text())
        need(
            observed["token_ids"] == m["token_ids"]
            and digest(observed["logprobs"]) == m["response_logprob_sha256"]
            and observed["prompt_tokens"] == m["prompt_tokens"]
            and observed["output_tokens"] == m["output_tokens"] == len(observed["logprobs"])
            and all(row is not None for row in observed["logprobs"])
            and observed["timings"]["cache_n"] == 0
            and not observed.get("drafts_offered")
            and not observed["timings"].get("draft_n"),
            "observer mismatch",
        )
        _link_telemetry(observed, m["telemetry"])
        if m["trace_enabled"]:
            need(sha(_safe(directory, "routes.tsv.gz")) == m["routes_sha256"], "route digest mismatch")
        return m
    except Blocked:
        raise
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OSError) as exc:
        raise Blocked(f"corrupt or incomplete Basalt capture: {exc}") from exc


def rows(directory, m=None):
    """Validate the complete grid. Always exhaust the iterator before using evidence."""
    m = m or manifest(directory)
    n = m["prompt_tokens"] + m["output_tokens"] - 1
    last = [-1] * M["layers"]
    renorm = None
    try:
        with gzip.open(_safe(Path(directory), "routes.tsv.gz"), "rt", encoding="ascii") as f:
            while line := f.readline(1024):
                need(len(line) < 1024 and line.endswith("\n"), "invalid row length")
                row = parse_row(line, m["prompt_tokens"], m["output_tokens"])
                l = row["layer_id"]
                need(
                    row["token_index"] == last[l] + 1,
                    "missing, duplicate, cached or disordered token/layer",
                )
                last[l] += 1
                if renorm is None:
                    renorm = row["renormalized"]
                need(renorm == row["renormalized"], "router normalization changed")
                yield row
    except (EOFError, OSError, UnicodeError) as exc:
        raise Blocked(f"truncated or unreadable trace: {exc}") from exc
    need(last == [n - 1] * M["layers"], "incomplete trace: every input must have every layer")


def ingest(directory, *, target=0):
    """Independent WeightLab schema: a reroute is not a sameModelDonor."""
    need(type(target) is int and 0 <= target < M["experts"], "invalid target")
    m = manifest(directory)
    summaries = {}
    for row in rows(directory, m):
        key = row["phase"], row["layer_id"]
        if key not in summaries:
            summaries[key] = {
                "phase": key[0],
                "traceSpec": {"layer": key[1], "expertCount": M["experts"], "topK": M["top_k"]},
                "routePositions": 0,
                "assignmentsByExpert": [0] * M["experts"],
                "gateMassByExpert": [0.0] * M["experts"],
                "staticResidencyKnown": 0,
                "staticVramSelections": 0,
                "enginePaths": collections.Counter(),
            }
        r = summaries[key]
        r["routePositions"] += 1
        r["enginePaths"][row["engine_path"]] += 1
        for idx, w, res in zip(
            row["selected_expert_ids"], row["router_weights"], row["static_vram_membership"]
        ):
            r["assignmentsByExpert"][idx] += 1
            r["gateMassByExpert"][idx] += w
            if res is not None:
                r["staticResidencyKnown"] += 1
                r["staticVramSelections"] += int(res)
    for r in summaries.values():
        c = r["assignmentsByExpert"]
        count = sum(c)
        r.update(
            assignments=count,
            occupiedExperts=sum(i > 0 for i in c),
            targetPositions=c[target],
            targetTokenOccupancy=c[target] / r["routePositions"],
            normalizedLoadEntropy=-sum(i / count * math.log(i / count) for i in c if i)
            / math.log(M["experts"]),
        )
    return {
        "schema": "weightlab.basalt.summary.v1",
        "evidence": "layer-traces",
        "inputSha256": m["inputSha256"],
        "telemetry": m["telemetry"],
        "arm": m["arm"],
        "target": target,
        "layers": [summaries[k] for k in sorted(summaries, key=lambda k: (k[0] != "prefill", k[1]))],
    }


def intervention_signature(directory, m):
    """Invert control labels and commit to every eligible position, ID and gate weight."""
    w = m["placement"]
    l, a, b = w["layer"], w["target"], w["donor"]
    affected = []
    positions = set()
    for row in rows(directory, m):
        if row["layer_id"] != l:
            continue
        for i, (idx, weight) in enumerate(zip(row["selected_expert_ids"], row["router_weights"])):
            if idx in (a, b):
                raw = a + b - idx if m["arm"] == "reroute_control" else idx
                affected.append((row["token_index"], i, raw, weight))
                positions.add(row["token_index"])
    return {
        "eligible_sha256": digest(affected),
        "count": len(affected),
        "rate": len(positions) / m["prompt_tokens"],
        "mass": math.fsum(a[-1] for a in affected),
    }
